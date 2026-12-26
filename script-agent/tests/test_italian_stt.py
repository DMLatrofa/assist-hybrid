"""An Italian ASR first pass is optional and cannot change the cloud retry."""
import asyncio
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, Mock, patch

from italian_stt import ItalianSTT, agree, load_italian_stt
from stt import AudioFormat, SttConfig, SttProfile, SttRuntime

IT = "Ti parlo in italiano. "
HELLO = "Ciao, assistente. "
LOCAL = SttProfile(kind="wyoming")
API = SttProfile(kind="api")
PCM = b"\x01\x12" * 24000


class AgreementTests(unittest.TestCase):
    def test_require_intact_introduction_and_two_equal_complete_transcripts(self):
        self.assertEqual(agree([HELLO + "Lo studio.", IT + "lo studio"]), "Lo studio.")
        self.assertEqual(agree([HELLO + "accendi la luce in studio", IT + "accendi la luce in studio!"]),
                         "accendi la luce in studio")
        for conflict in ("scena", "Ciao studio Hobby", "21 gradi", "Non farlo", None):
            self.assertIsNone(agree([conflict, IT + "accendi scrivania"]))
        for first, second in (("Ciao assistentemente, sì", IT + "sì"),
                              (HELLO + "studio", "studio"), (HELLO + "Lo studio", IT + "Lo studio Hobby"),
                              (HELLO + "E a 21 gradi", IT + "E a 22 gradi"),
                              (HELLO + "Spegni?", IT + "Spegni")):
            self.assertIsNone(agree([first, second]))

    def test_never_outvote_a_conflicting_instruction(self):
        for other in ("Non accendere la luce in studio", "Spegni la luce in studio",
                      "Accendi la luce in studio Hobby", "Accendi la luce in studio?",
                      "Accendi la luce in studio e in corridoio", "Off la luce in studio"):
            self.assertIsNone(agree([HELLO + "Accendi la luce in studio.", IT + other]))
            self.assertIsNone(agree(["Per favore, Accendi la luce in studio.",
                                     HELLO + other, IT + "Accendi la luce in studio."]))
        for bad in ("22<unk>C", "la luce\naccendi", "…", "La temperatura a 21<unk>"):
            self.assertIsNone(agree([HELLO + bad, IT + bad]))
        self.assertIsNone(agree(["", ""]))
        self.assertEqual(agree(["Ciao assistente.", "Ti parlo in italiano."]), "")

    def test_no_model_import_unless_opted_in_to_local_wyoming(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            with patch("italian_stt._build_decoder", side_effect=RuntimeError) as build:
                self.assertIsNone(load_italian_stt(root, LOCAL))
                (root/"enabled").touch()
                for kind in ("none","api"):
                    self.assertIsNone(load_italian_stt(root, SttProfile(kind=kind)))
                build.assert_not_called()
                self.assertIsNone(load_italian_stt(root, LOCAL))
                build.assert_called_once()


class EngineTests(unittest.IsolatedAsyncioTestCase):
    async def test_recording_cannot_start_during_a_configuration_change(self):
        from intent_server import ScriptAgentEventHandler
        from types import SimpleNamespace
        from wyoming.asr import Transcribe
        runtime = SttRuntime(SttConfig(LOCAL), accelerator=Mock())
        handler = object.__new__(ScriptAgentEventHandler)
        state = SimpleNamespace(stt_runtime=runtime, configuration_lock=threading.Lock(),
                                configuration_revision=5, model_rebuilding=threading.Event())
        handler.state = state
        handler._audio = bytearray()
        handler.write_event = AsyncMock()
        event = Transcribe(language="it", context=dict(script_agent_audio=1, turn_id="t",
                           audio_token="k", conversation_id="s")).event()
        state.model_rebuilding.set()
        self.assertFalse(await handler._handle_event(event))
        state.model_rebuilding.clear()
        with state.configuration_lock:
            self.assertFalse(await handler._handle_event(event))
        self.assertTrue(await handler._handle_event(event))
        self.assertEqual(handler._speech_revision, 5)

    async def test_changed_alias_between_recording_and_interpretation_cannot_dispatch(self):
        from conversation import ConversationCoordinator
        from test_conversation import fixture
        state = fixture()
        self.addCleanup(state.llama_executor.shutdown)
        runtime = SttRuntime(SttConfig(LOCAL), accelerator=Mock(try_decode=AsyncMock(return_value="accendi studio")))
        state.stt_runtime = runtime
        coordinator = ConversationCoordinator(state)
        text = await runtime.primary("turn", "token", PCM, AudioFormat(), "it", "chat",
                                     revision=state.configuration_revision)
        state.configuration_revision += 1
        response = await coordinator.handle("chat", text, "it", turn_id="turn", audio_token="token")
        self.assertIn("configuration-changed", response.issues)
        self.assertNotIn("turn", runtime.vault.records)
        stale = await coordinator.handle("other", text, "it", turn_id="other", audio_token="not-bound")
        self.assertNotEqual(stale.kind, "accepted")
        state.hass.call_service.assert_not_awaited()

    async def test_native_timeout_and_cancellation_keep_busy_until_worker_finishes(self):
        for cancel in (False, True):
            entered, release = threading.Event(), threading.Event()
            def slow(audio):
                entered.set()
                release.wait(2)
                return "Late"
            engine = ItalianSTT(slow, timeout=1 if cancel else .05)
            self.addCleanup(engine.close)
            try:
                pending = asyncio.create_task(engine.try_decode(PCM))
                self.assertTrue(await asyncio.to_thread(entered.wait, 1))
                if cancel:
                    pending.cancel()
                    with self.assertRaises(asyncio.CancelledError):
                        await pending
                else:
                    self.assertIsNone(await pending)
                self.assertIsNone(await engine.try_decode(PCM))
            finally:
                release.set()

    async def test_up_to_fifteen_seconds_uses_local_acceleration_without_truncation(self):
        engine = Mock(try_decode=AsyncMock(return_value="Frase completa"))
        provider = AsyncMock(return_value="Whisper")
        runtime = SttRuntime(SttConfig(LOCAL), accelerator=engine, provider=provider)
        for seconds in (6, 9, 10, 12, 15):
            clip = bytes(32000 * seconds)
            result = await runtime.primary(str(seconds), str(seconds), clip, AudioFormat(), "it", "session")
            self.assertEqual(result, "Frase completa")
            engine.try_decode.assert_awaited_with(clip)
        provider.assert_not_awaited()
        long_clip = clip + b"00"
        result = await runtime.primary("l", "l", long_clip, AudioFormat(), "it", "session")
        self.assertEqual(result, "Whisper")
        self.assertEqual(provider.await_args.args[1], long_clip)
        self.assertEqual(engine.try_decode.await_count, 5)

    def test_long_utterances_get_more_time_without_delaying_short_commands(self):
        from italian_stt import decode_timeout
        self.assertEqual(decode_timeout(6 * 32000), 1.5)
        self.assertGreater(decode_timeout(15 * 32000), decode_timeout(10 * 32000))
        self.assertLessEqual(decode_timeout(15 * 32000), 4)

    async def test_only_italian_primary_and_original_audio_for_fallback(self):
        accelerated = AsyncMock(return_value="Lo studio")
        engine = Mock(try_decode=accelerated)
        provider = AsyncMock(return_value="normal")
        runtime = SttRuntime(SttConfig(LOCAL,API),provider=provider,accelerator=engine)
        for turn in ("a","b"):
            self.assertEqual(await runtime.primary(turn,turn,PCM,AudioFormat(),"it-IT","session"), "Lo studio")
            self.assertTrue(runtime.vault.bind("session",turn,turn))
            self.assertEqual(runtime.vault.get("session",turn).provider, "parakeet")
        provider.assert_not_awaited()
        self.assertEqual((await runtime.correct("session",["a","b"],"it"))[0],["normal","normal"])
        for call in provider.await_args_list:
            self.assertEqual(call.args[1],PCM)
        for kind,language,data in (("api","it",PCM),("wyoming","en",PCM),
                                   ("wyoming","it",PCM*10+b"00"),("wyoming","it",b"1234")):
            other = SttRuntime(SttConfig(SttProfile(kind=kind)),provider=provider,accelerator=engine)
            self.assertEqual(await other.primary("x","t",data,AudioFormat(),language,"s"),"normal")
        self.assertEqual(accelerated.await_count,2)

    async def test_disagreement_silence_references_and_unavailable_model(self):
        provider = AsyncMock(return_value="normal")
        engine = Mock(try_decode=AsyncMock(side_effect=[None, "", "testo"]))
        runtime = SttRuntime(SttConfig(LOCAL),provider=provider,accelerator=engine)
        self.assertEqual(await runtime.primary("t1","t1",PCM,AudioFormat(),"it","s"),"normal")
        self.assertEqual(await runtime.primary("t2","t2",PCM,AudioFormat(),"it","s"),"")
        self.assertEqual(await runtime.primary("t3","t3",PCM,AudioFormat(),"it"),"normal")
        self.assertEqual(await runtime.primary("t4","t4",PCM,AudioFormat(),"it","s",revision=7),"testo")
        self.assertEqual(runtime.vault.size,0)
        self.assertTrue(runtime.vault.bind("s","t4","t4"))
        record=runtime.vault.get("s","t4")
        self.assertEqual((record.audio,record.revision),(b"",7))
        self.assertEqual(provider.await_count,2)

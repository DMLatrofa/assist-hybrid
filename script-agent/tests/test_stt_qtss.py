import io
import unittest
import wave
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from wyoming.asr import Transcribe, Transcript
from wyoming.audio import AudioStart, AudioChunk, AudioStop

from intent_server import ScriptAgentEventHandler
from stt import AudioFormat, SttConfig, SttError, SttProfile, SttRuntime


class QtssTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.provider = AsyncMock()
        self.runtime = SttRuntime(
            SttConfig(SttProfile(kind="wyoming"), SttProfile(kind="api")),
            provider=self.provider,
        )

    async def primary(self, text):
        self.provider.return_value = text
        return await self.runtime.primary("turn", "token", b"abcd",
                                          AudioFormat(), "it-IT", "session")

    async def test_complete_credit_is_silence_and_never_enters_vault(self):
        for text in (
            "Sottotitoli a cura di QTSS",
            "...  ...  ...  ...  ...  ...  ...  ...",
            "… …",
            "  SOTTOTITOLI  E revisione\n a cura di q.T.s.S...  ",
            "\tSottotitoli a cura di Q. T. S. S.! ",
            "sottotitoli e revisione a cura di qtss…",
            "Sottotitoli a cura di QTSS ! ?",
        ):
            with self.subTest(text=text):
                self.runtime.vault.discard_unbound("session", "turn", "token")
                self.assertEqual(await self.primary(text), "")
                self.assertFalse(self.runtime.vault.bind("session", "turn", "token"))
                self.assertEqual(self.runtime.vault.size, 0)
                self.assertTrue(self.runtime.diagnostics[-1].get("no_speech"))

    async def test_credit_with_additional_words_or_other_name_is_preserved(self):
        for text in (
            "Cosa significa sottotitoli a cura di QTSS?",
            "... lo studio ...",
            "Sottotitoli a cura di QTSS. Accendi lo Studio.",
            "Sottotitoli e revisione a cura di Mario.",
            "Sottotitoli a cura di QTSS2.",
            "Sottotitoli a cura di Q.T.S.",
        ):
            with self.subTest(text=text):
                self.assertEqual(await self.primary(text), text)
                self.assertTrue(self.runtime.vault.bind("session", "turn", "token"))
                self.runtime.vault.discard("session", "turn")

    async def test_wyoming_bridge_returns_empty_transcript(self):
        self.provider.return_value = "Sottotitoli a cura di QTSS."
        handler = object.__new__(ScriptAgentEventHandler)
        handler.state = SimpleNamespace(stt_runtime=self.runtime)
        handler._speech, handler._audio = None, bytearray()
        handler.write_event = AsyncMock()
        context = {"script_agent_audio": 1, "conversation_id": "session",
                   "turn_id": "turn", "audio_token": "token"}
        for event in (
            Transcribe(language="it", context=context).event(),
            AudioStart(16000, 2, 1).event(),
            AudioChunk(16000, 2, 1, b"abcd").event(),
            AudioStop().event(),
        ):
            self.assertTrue(await handler._handle_event(event))
        transcript = Transcript.from_event(handler.write_event.await_args.args[0])
        self.assertEqual(transcript.text, "")
        self.assertEqual(self.runtime.vault.size, 0)

    async def test_fallback_rejects_credit_in_either_recording(self):
        for results, calls in (
            (["Sottotitoli a cura di QTSS.", "lo Studio"], 1),
            (["accendi", "Sottotitoli e revisione a cura di Q.T.S.S."], 2),
        ):
            with self.subTest(results=results):
                self.runtime.vault.discard("session", "first", "second")
                for turn, audio in (("first", b"abcd"), ("second", b"efgh")):
                    self.runtime.vault.put(turn, "token-" + turn, audio, AudioFormat(), "session")
                    self.assertTrue(self.runtime.vault.bind("session", turn, "token-" + turn))
                self.provider.reset_mock()
                self.provider.side_effect = results
                with self.assertRaises(SttError):
                    await self.runtime.correct("session", ["first", "second"], "it")
                self.assertEqual(self.provider.await_count, calls)
                self.runtime.vault.discard("session", "first", "second")


class SilentAudioTesterTests(unittest.TestCase):
    def test_silence_stops_before_answer_or_cloud_correction(self):
        from test_conversation import fixture
        from web_server import make_web_server

        def upload():
            buf = io.BytesIO()
            with wave.open(buf, "wb") as w:
                w.setparams((1, 2, 16000, 0, "NONE", ""))
                w.writeframes(b"\x00" * 640)
            buf.seek(0)
            return (buf, "sample.wav")

        state = fixture()
        state.recognizer.ready = True
        self.addCleanup(state.llama_executor.shutdown)
        state.session_ttl, state.session_turns = 900, 12
        cfg = SttConfig(SttProfile(kind="wyoming"), SttProfile(kind="api"))
        state.stt_runtime = SttRuntime(cfg)
        client = make_web_server(state, Path(__file__).parents[1] / "src/benchmark.yaml").test_client()
        headers = client.get("/status").headers
        if "X-Admin-CSRF" in headers:
            client.environ_base["HTTP_X_ADMIN_CSRF"] = headers["X-Admin-CSRF"]
        for phrases, kinds in [
            (["Sottotitoli a cura di QTSS."], ["no-speech"]),
            (["Mettiamo 22 gradi", "Sottotitoli a cura di QTSS."], ["clarify", "no-speech"]),
        ]:
            provider = AsyncMock(side_effect=phrases)
            with patch("stt.SttRuntime", side_effect=lambda config, **kw: SttRuntime(config, provider=provider, **kw)):
                response = client.post("/test/stt", data={
                    "first": upload(), "second": upload(), "allow_remote": "yes"})
            self.assertEqual(response.status_code, 200)
            self.assertEqual([r["kind"] for r in response.json["turns"]], kinds)
            self.assertEqual(response.json["turns"][-1]["transcript"], "")
            self.assertNotIn("QTSS", str(response.json))
            self.assertEqual([r["stage"] for r in response.json["diagnostics"]], ["primary"] * len(kinds))

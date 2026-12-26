"""Live capture and playback stay separate from the operational audio path."""
import io
import threading
import unittest
import wave
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

from wyoming.asr import Transcribe, Transcript
from wyoming.audio import AudioStart, AudioChunk, AudioStop

from audio_debug import AudioDebug, WINDOW
from conversation import ConversationCoordinator, Plan
from diagnostics import Diagnostics
from intent_server import ScriptAgentEventHandler
from italian_stt import Disagreement
from stt import AudioFormat, SttConfig, SttProfile, SttRuntime
from test_phase6_release_candidate import ADMIN_TOKEN, AUTH, FIXTURE, REMOTE
from test_room_heating import heating, CONTROL
from web_server import make_web_server


PCM = b"\x04\x10" * 8000


class DebugTests(unittest.TestCase):
    def setUp(self):
        self.now = 1
        self.debug = AudioDebug(clock=lambda: self.now)
        self.addCleanup(self.debug.stop)

    def capture(self, text="Speni studio", epoch=None):
        self.debug.capture(epoch or self.debug.epoch(), "session", "turn", PCM, text, {})

    def test_limit_no_retroactive_capture_and_expiry_without_refresh(self):
        self.capture()
        self.assertFalse(self.debug.snapshot()["items"])
        self.debug.start()
        epoch = self.debug.epoch()
        self.capture("oldest")
        first = self.debug.snapshot()["items"][0]["id"]
        for i in range(100):
            self.capture(str(i))
        self.assertIsNone(self.debug.wav(first))
        self.assertEqual(len(self.debug.snapshot()["items"]), 100)
        self.assertEqual(self.debug.snapshot()["items"][0]["transcript"], "99")
        self.now += WINDOW - 1
        self.debug.start()
        self.assertEqual(self.debug.snapshot()["remaining"], 1)
        self.now += 1
        self.assertIsNone(self.debug.epoch())
        self.assertEqual(self.debug.snapshot()["items"], [])
        self.debug.start()
        self.capture(epoch=epoch)
        self.assertFalse(self.debug.snapshot()["items"])
        self.capture()
        self.debug._timeout(epoch)
        self.assertTrue(self.debug.snapshot()["items"])
        self.debug._timeout(self.debug.epoch())
        self.assertFalse(self.debug.snapshot()["items"])

    def test_admin_only_wav_annotations_deletion_and_no_metadata_leak(self):
        state = SimpleNamespace(stt_runtime=SimpleNamespace(audio_debug=self.debug),
                                session_ttl=900, session_turns=12, recognizer=SimpleNamespace(ready=True))
        client = make_web_server(state, FIXTURE, admin_token=ADMIN_TOKEN).test_client()
        path = "/diagnostics/audio"
        self.assertEqual(client.get(path, environ_overrides=REMOTE).status_code, 401)
        self.assertEqual(client.get(path).status_code, 401)
        page = client.get("/diagnostics", headers=AUTH)
        self.assertIn(b"Voice debugging", page.data)
        self.assertEqual(client.post(path, headers=AUTH, json={"action": "start"}).status_code, 403)
        headers = dict(AUTH, **{"X-Admin-CSRF": page.headers["X-Admin-CSRF"]})

        def post(action, **kw):
            return client.post(path, headers=headers, json=dict(action=action, **kw))

        self.assertEqual(post("invalid").status_code, 400)
        self.assertTrue(post("start").json["enabled"])
        self.capture()
        self.assertNotIn(b"Speni", client.get("/diagnostics.json", headers=AUTH).data)
        self.assertNotIn(b"Speni", client.get("/diagnostics", headers=AUTH).data)
        item_id = client.get(path, headers=AUTH).json["items"][0]["id"]
        clip = path + "/" + item_id + ".wav"
        self.assertEqual(client.get(clip).status_code, 401)
        result = client.get(clip, headers=AUTH)
        self.assertEqual(result.headers["Cache-Control"], "no-store")
        with wave.open(io.BytesIO(result.data)) as wav:
            self.assertEqual(wav.getframerate(), 16000)
            self.assertEqual(wav.readframes(wav.getnframes()), PCM)
        self.assertEqual(post("annotate", id=item_id, reference="x"*401).status_code, 400)
        scored = post("annotate", id=item_id, reference="Spegni studio!").json
        self.assertEqual([scored[k] for k in ("reviewed", "errors", "words", "exact")], [1, 1, 2, 0])
        self.assertEqual(post("annotate", id=item_id, reference="speni STUDIO.").json["exact"], 1)
        self.assertEqual(post("delete", id=item_id).json["reviewed"], 0)
        self.assertEqual(client.get(clip, headers=AUTH).status_code, 404)
        self.capture()
        self.assertFalse(post("stop").json["items"])
        self.assertIsNone(self.debug.epoch())


class LiveTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.engine = SimpleNamespace(try_decode=AsyncMock(return_value="Spegni termosifone studio"))
        self.provider = AsyncMock(side_effect=AssertionError("unexpected external call"))
        self.diag = Diagnostics()
        self.runtime = SttRuntime(SttConfig(SttProfile(kind="wyoming"),
                                  SttProfile(kind="api", protocol="deepseek")),
                                  accelerator=self.engine, diagnostics=self.diag, provider=self.provider)
        self.debug = self.runtime.audio_debug
        self.addCleanup(self.debug.stop)

    async def test_only_live_audio_with_session_and_epoch_includes_readings(self):
        self.debug.start()
        epoch = self.debug.epoch()
        await self.runtime.primary("test", "token", PCM, AudioFormat(), "it", "session")
        self.runtime.provider = AsyncMock(return_value="Test senza sessione")
        await self.runtime.primary("anonymous", "token", PCM, AudioFormat(), "it", debug_epoch=epoch)
        self.runtime.provider = self.provider
        self.assertFalse(self.debug.snapshot()["items"])
        self.engine.try_decode.return_value = Disagreement(("spegni studio", "spegni bagno"))
        await self.runtime.primary("a", "secret", PCM, AudioFormat(), "it", "user", debug_epoch=epoch)
        sample = self.debug.snapshot()["items"][0]
        self.assertEqual(sample["readings"], ["spegni studio", "spegni bagno"])
        self.assertNotIn("spegni", str(self.diag.snapshot()))
        self.assertNotIn("secret", str(sample))
        self.debug.annotate(sample["id"], "spegni bagno")
        self.assertEqual(self.debug.snapshot()["errors"], 2)
        self.debug.stop()
        self.assertIsNone(self.debug.wav(sample["id"]))
        self.assertTrue(self.runtime.vault.bind("user", "a", "secret"))
        self.provider.assert_not_awaited()

    async def test_live_round_trip_and_stop_in_flight(self):
        handler = object.__new__(ScriptAgentEventHandler)
        state = heating()
        state.stt_runtime = self.runtime
        state.model_rebuilding = threading.Event()
        state.configuration_lock = threading.Lock()
        state.configuration_revision = 7
        state.recognizer.ready = True
        plan = Plan("accepted", command="Spegni termosifone studio")
        state.conversation_coordinator = SimpleNamespace(handle=AsyncMock(return_value=plan))
        handler.state = state
        handler.write_event = AsyncMock()
        handler._audio = bytearray()
        handler._speech = None
        context = dict(script_agent_audio=1, turn_id="first", audio_token="token", conversation_id="user")
        self.debug.start()
        for turn in ("first", "second"):
            context["turn_id"] = turn
            await handler._handle_event(Transcribe(language="it", context=context).event())
            await handler._handle_event(AudioStart(16000, 2, 1).event())
            await handler._handle_event(AudioChunk(16000, 2, 1, PCM).event())
            if turn == "second":
                self.debug.stop()
                self.debug.start()
            await handler._handle_event(AudioStop().event())
            await handler._handle_event(Transcript(text=plan._command, language="it", context=context).event())
            items = self.debug.snapshot()["items"]
            if turn == "first":
                self.assertEqual(items[0]["outcome"], "accepted")
                self.assertEqual(items[0]["command"], plan._command)
                self.assertIn("intent_ms", items[0])
            else:
                self.assertFalse(items)
        self.provider.assert_not_awaited()
        state.hass.call_service.assert_not_called()

    async def test_trial_never_returns_spoken_text_even_across_timeout(self):
        handler = object.__new__(ScriptAgentEventHandler)
        state = heating()
        state.stt_runtime = self.runtime
        state.model_rebuilding = threading.Event()
        state.configuration_lock = threading.Lock()
        state.configuration_revision = 7
        handler.state = state
        handler.write_event = AsyncMock()
        handler._audio = bytearray()
        handler._speech = None
        now = 12
        self.debug._clock = lambda: now
        self.assertTrue(self.debug.start(trial=True))
        self.assertEqual(self.debug.snapshot()["trial_seconds"], 600)
        for turn in ("trial", "expiring", "normal"):
            context = dict(script_agent_audio=1, turn_id=turn, audio_token="token", conversation_id="user")
            await handler._handle_event(Transcribe(language="it", context=context).event())
            await handler._handle_event(AudioStart(16000, 2, 1).event())
            await handler._handle_event(AudioChunk(16000, 2, 1, PCM).event())
            if turn == "expiring":
                now += 601
            await handler._handle_event(AudioStop().event())
            text = Transcript.from_event(handler.write_event.await_args.args[0]).text
            if turn == "normal":
                self.assertEqual(text, "Spegni termosifone studio")
            else:
                self.assertEqual(text, "")
                self.assertFalse(self.runtime.vault.records)
        self.assertEqual(self.debug.snapshot()["trial_seconds"], 0)
        self.assertEqual(len(self.debug.snapshot()["items"]), 2)
        self.assertEqual(self.debug.snapshot()["items"][0]["transcript"], "Spegni termosifone studio")
        self.provider.assert_not_awaited()
        state.hass.call_service.assert_not_called()

    async def test_trial_blocks_api_primary(self):
        from stt import SttError
        provider = AsyncMock()
        runtime = SttRuntime(SttConfig(SttProfile(kind="api"), None), provider=provider)
        with self.assertRaises(SttError):
            await runtime.primary("turn", "token", PCM, AudioFormat(), "it", "user", trial=True)
        provider.assert_not_awaited()

    async def test_misheard_heat_shutdown_needs_confirmation_and_skips_model(self):
        state = heating()
        state.recognizer.get_tool_calls = Mock(return_value=([], ""))
        agent = ConversationCoordinator(state)
        for text, room in (("Spegnite l'omosifone studio.", "studio"),
                           ("Spegni il ternosifone dello studio.", "studio"),
                           ("Speni il termosifone dello Studio Hobby", "studio_hobby"),
                           ("Speni riscaldamento camera", "camera_da_letto")):
            first = await agent.handle(text, text, "it", dry_run=True)
            self.assertEqual(first.kind, "clarify")
            self.assertFalse(first.calls)
            self.assertIn("spegnere", first.text)
            result = await agent.handle(text, "Sì.", "it", dry_run=True)
            self.assertEqual([(c.tool_id, c.variables) for c in result.calls],
                             [(CONTROL, {"stanza": room, "action": "off"})])
        state.recognizer.get_tool_calls.assert_not_called()
        for text in ("Non speni termosifone studio", "Speni termosifone studio e camera",
                     "Speni termosifone cucina", "Speni termosifone studio?"):
            self.assertNotEqual((await agent.handle(text, text, "it", dry_run=True)).source, "dictionary")
            self.assertFalse((await agent.handle(text, "Sì", "it", dry_run=True)).calls)
        state.hass.call_service.assert_not_called()

"""Cloud routing must honor provider decisions before retaining or sending audio."""
import unittest
from unittest.mock import AsyncMock, patch

import chatgpt_plan
from conversation import ConversationCoordinator
from providers import ProviderConfig, OpenAIProvider, ToolAdapter
from stt import AudioFormat, SttConfig, SttError, SttProfile, SttRuntime, transcribe
from test_conversation import fixture
from test_phase7_planning import InlineExecutor


class CloudFlowTests(unittest.IsolatedAsyncioTestCase):
    async def test_custom_ha_session_ids_bind_without_relaxing_turn_and_token_validation(self):
        primary = SttProfile(kind="wyoming")
        for session in ("kitchen.voice", "voice:kitchen", "microfono caffè"):
            for fallback in (None, SttProfile(kind="api")):
                with self.subTest(session=session, fallback=fallback):
                    runtime = SttRuntime(SttConfig(primary, fallback),
                                         provider=AsyncMock(side_effect=["a", "b", "first", "second"]))
                    for turn in ("a", "b"):
                        await runtime.primary(turn, turn, b"abcd", AudioFormat(), "it", session, revision=3)
                        self.assertFalse(runtime.vault.bind("other", turn, turn))
                        self.assertTrue(runtime.vault.bind(session, turn, turn))
                    if fallback:
                        result, _ = await runtime.correct(session, ["a", "b"], "it")
                        self.assertEqual(result, ["first", "second"])
                    else:
                        self.assertEqual(runtime.vault.size, 0)
                    for turn, token in (("bad.id", "tok"), ("id", "bad:token")):
                        with self.assertRaises(ValueError):
                            runtime.vault.put(turn, token, b"abcd", AudioFormat(), session)
                    runtime.vault.put("c", "c", b"abcd", AudioFormat())
                    for invalid in ("", "a" * 129, None, 1):
                        self.assertFalse(runtime.vault.bind(invalid, "c", "c"))

    async def test_declined_tool_turn_never_retries_with_audio(self):
        for decline_at in (1, 2):
            with self.subTest(decline_at=decline_at):
                state = fixture()
                self.addCleanup(state.llama_executor.shutdown)
                state.llama_executor = InlineExecutor()
                state.provider_config = ProviderConfig.parse({
                    "mode": "hybrid", "tools": {"kind": "chatgpt", "model": "auto"}})
                requests = []
                def respond(profile, payload):
                    requests.append(payload)
                    part = ({"type": "refusal", "refusal": "Declined."} if len(requests) >= decline_at
                            else {"type": "output_text", "text": "Which room?"})
                    return chatgpt_plan._completed({"status": "completed",
                        "output": [{"type": "message", "content": [part]}]}, {"light"})
                state.recognizer = ToolAdapter(OpenAIProvider(state.provider_config.tools, respond))
                state.recognizer.load([state.tools["light"].tool])
                provider = AsyncMock(side_effect=["accendi", "studio", "accendi", "studio"])
                runtime = state.stt_runtime = SttRuntime(
                    SttConfig(SttProfile(kind="wyoming"), SttProfile(kind="api", protocol="deepseek")),
                    provider=provider)
                agent = ConversationCoordinator(state)
                for key in ("a", "b")[:decline_at]:
                    text = await runtime.primary(key, key, key.encode() * 16000, AudioFormat(), "it",
                                                 "room", revision=state.configuration_revision)
                    plan = await agent.handle("room", text, "it", turn_id=key, audio_token=key)
                self.assertEqual(provider.await_count, decline_at)
                self.assertEqual(len(requests), decline_at)
                self.assertEqual((plan.kind, plan.text, plan.calls), ("reply", "Declined.", []))
                self.assertEqual(runtime.vault.size, 0)
                self.assertIsNone(agent._session("room").pending)

    async def test_no_audio_or_probe_to_official_stt_without_a_key(self):
        for host, protocol in [("https://api.openai.com/v1", "openai"),
                               ("https://api.deepseek.com/v1/tools/asr", "deepseek"),
                               ("https://API.DEEPSEEK.COM:443", "deepseek")]:
            for probe in (False, True):
                with self.subTest(host=host, probe=probe):
                    profile = SttProfile(kind="api", endpoint=host, protocol=protocol, model="gpt-transcribe")
                    with patch("aiohttp.ClientSession", side_effect=AssertionError("network opened")):
                        with self.assertRaises(SttError):
                            await transcribe(profile, bytes(32000), AudioFormat(), "it", probe=probe)

    async def test_wyoming_silence_proves_connectivity_but_is_not_a_command(self):
        from wyoming.asr import Transcript
        profile = SttProfile(kind="wyoming", endpoint="tcp://127.0.0.1:10300")
        with patch("stt.AsyncTcpClient") as factory, patch("asyncio.BaseEventLoop.getaddrinfo",
                new=AsyncMock(return_value=[(0, 0, 0, "", ("127.0.0.1", 10300))])):
            client = factory.return_value.__aenter__.return_value
            client.read_event = AsyncMock(side_effect=[Transcript(text="").event(), None])
            self.assertEqual(await transcribe(profile, bytes(32000), AudioFormat(), "it", probe=True), "")
            client.read_event = AsyncMock(side_effect=[Transcript(text="").event(), None])
            with self.assertRaises(SttError):
                await transcribe(profile, bytes(32000), AudioFormat(), "it")

    async def test_unavailable_speech_fallback_does_not_hold_audio_or_skip_wyoming(self):
        from test_ask_before_stt import disagree
        from unittest.mock import Mock
        primary = SttProfile(kind="wyoming", endpoint="tcp://127.0.0.1:10300")
        fallback = SttProfile(kind="api", endpoint="https://api.openai.com/v1", model="gpt-transcribe")
        engine = Mock(languages=("it",), try_decode=AsyncMock(return_value=disagree()))
        runtime = SttRuntime(SttConfig(primary, fallback), accelerator=engine)
        runtime.provider = AsyncMock(return_value="spegni studio")
        text = await runtime.primary("turn", "token", bytes(16000), AudioFormat(), "it", "chat", revision=7)
        self.assertEqual(text, "spegni studio")
        self.assertEqual(runtime.provider.await_args.args[0], primary)
        self.assertEqual(runtime.vault.size, 0)

    async def test_plain_stt_can_start_while_another_room_is_waiting_on_ha(self):
        import asyncio
        from intent_server import ScriptAgentEventHandler
        from test_home_profile import fixture as home
        from wyoming.asr import Transcribe, Transcript
        from wyoming.audio import AudioStart, AudioChunk, AudioStop

        state, _ = home()
        state.stt_runtime = SttRuntime(SttConfig(SttProfile(kind="wyoming")),
                                       provider=AsyncMock(return_value="accendi studio"))
        handler = object.__new__(ScriptAgentEventHandler)
        handler.state = state
        handler._audio = bytearray()
        handler.write_event = AsyncMock()
        context = dict(script_agent_audio=1, conversation_id="desk", turn_id="a", audio_token="token")
        start = Transcribe(language="it", context=context).event()
        state.model_rebuilding.set()
        self.assertFalse(await handler._handle_event(start))
        state.model_rebuilding.clear()

        arrived, release = asyncio.Event(), asyncio.Event()
        async def service(*args, **kwargs):
            arrived.set()
            await release.wait()
        state.hass.call_service.side_effect = service
        coord = ConversationCoordinator(state)
        first = asyncio.create_task(coord.handle("other", "accendi lampada", "it"))
        try:
            await asyncio.wait_for(arrived.wait(), 2)
            self.assertTrue(state.configuration_lock.locked())
            self.assertTrue(await handler._handle_event(start))
        finally:
            release.set()
            await first
        for event in (AudioStart(16000, 2, 1), AudioChunk(16000, 2, 1, bytes(16000)), AudioStop()):
            self.assertTrue(await handler._handle_event(event.event()))
        transcript = Transcript.from_event(handler.write_event.await_args.args[0])
        plan = await coord.handle("desk", transcript.text, "it", turn_id="a", audio_token="token")
        self.assertEqual(plan.targets, ("light.desk",))
        self.assertEqual(state.hass.call_service.await_count, 2)

    async def test_voice_without_active_fallback_cannot_follow_a_reassigned_alias(self):
        from intent_server import ScriptAgentEventHandler
        from test_home_profile import fixture as home
        from wyoming.asr import Transcribe, Transcript
        from wyoming.audio import AudioStart, AudioChunk, AudioStop

        primary = SttProfile(kind="wyoming", endpoint="tcp://127.0.0.1:10300")
        keyless = SttProfile(kind="api", endpoint="https://api.openai.com/v1", model="gpt-transcribe")
        for fallback in (keyless, None):
            for changed in (True, False):
                with self.subTest(fallback=fallback, changed=changed):
                    state, _ = home()
                    state.stt_runtime = SttRuntime(SttConfig(primary, fallback),
                                                   provider=AsyncMock(return_value="accendi studio"))
                    handler = object.__new__(ScriptAgentEventHandler)
                    handler.state = state
                    handler._speech, handler._audio = None, bytearray()
                    handler.write_event = AsyncMock()
                    context = dict(script_agent_audio=1, conversation_id="one", turn_id="a", audio_token="token")
                    for event in (Transcribe(language="it", context=context), AudioStart(16000, 2, 1),
                                  AudioChunk(16000, 2, 1, bytes(16000)), AudioStop()):
                        self.assertTrue(await handler._handle_event(event.event()))
                    transcript = Transcript.from_event(handler.write_event.await_args.args[0])
                    self.assertEqual(state.stt_runtime.vault.size, 0)
                    if changed:
                        desk, lamp = state.home_profile["items"][:2]
                        desk["names"], lamp["names"] = lamp["names"], desk["names"]
                        state.configuration_revision += 1
                    plan = await ConversationCoordinator(state).handle(
                        "one", transcript.text, "it", turn_id="a", audio_token="token")
                    if changed:
                        self.assertEqual(plan.issues, ["configuration-changed"])
                        state.hass.call_service.assert_not_awaited()
                    else:
                        self.assertEqual(plan.targets, ("light.desk",))
                        state.hass.call_service.assert_awaited_once()
                    self.assertNotIn("a", state.stt_runtime.vault.records)

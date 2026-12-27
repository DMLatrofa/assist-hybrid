import unittest

from stt import AudioVault, AudioFormat, SttProfile, SttConfig


class AudioTests(unittest.TestCase):
    def test_exact_single_use_token_and_session(self):
        vault = AudioVault()
        vault.put("turn-a", "secret-a", b"first!", AudioFormat())
        vault.put("turn-b", "secret-b", b"second", AudioFormat())
        self.assertFalse(vault.bind("session-b", "turn-a", "secret-b"))
        self.assertTrue(vault.bind("session-a", "turn-a", "secret-a"))
        self.assertFalse(vault.bind("session-b", "turn-a", "secret-a"))
        self.assertEqual(vault.get("session-a", "turn-a").audio, b"first!")
        self.assertIsNone(vault.get("session-b", "turn-a"))
        self.assertTrue(vault.bind("session-b", "turn-b", "secret-b"))
        self.assertEqual(vault.get("session-b", "turn-b").audio, b"second")

    def test_unbound_cleanup_requires_exact_identity(self):
        vault = AudioVault()
        vault.put("turn", "token", b"abcd", AudioFormat(), "session")
        vault.discard_unbound("other", "turn", "token")
        vault.discard_unbound("session", "turn", "wrong")
        self.assertEqual(vault.size, 4)
        self.assertTrue(vault.bind("session", "turn", "token"))
        vault.discard_unbound("session", "turn", "token")
        self.assertEqual(vault.size, 4)
        vault.put("unused", "token2", b"abcd", AudioFormat(), "session")
        vault.discard_unbound("session", "unused", "token2")
        self.assertEqual(vault.size, 4)

    def test_expiry_and_limits(self):
        now = [0]
        vault = AudioVault(ttl=2, max_bytes=8, max_items=2, clock=lambda: now[0])
        vault.put("a", "x", b"1234", AudioFormat())
        vault.put("b", "y", b"5678", AudioFormat())
        vault.put("c", "z", b"1234", AudioFormat())
        self.assertFalse(vault.bind("s", "a", "x"))
        with self.assertRaises(ValueError):
            vault.put("d", "w", b"123456789", AudioFormat())
        now[0] = 3
        self.assertFalse(vault.bind("s", "c", "z"))
        self.assertEqual(vault.size, 0)

    def test_mode_validation(self):
        api = {"kind": "api", "model": "whisper", "endpoint": "https://example.com/v1"}
        local = {"kind": "wyoming", "endpoint": "tcp://127.0.0.1:10300"}
        self.assertEqual(SttConfig.parse("hybrid", local, api).fallback.kind, "api")
        self.assertEqual(SttConfig.parse("api", api, None).primary.kind, "api")
        with self.assertRaises(ValueError):
            SttConfig.parse("local", local, api)
        with self.assertRaises(ValueError):
            SttConfig.parse("api", local, None)
        with self.assertRaises(ValueError):
            SttProfile.parse({"kind": "wyoming", "endpoint": "tcp://example.com:10300"})


import asyncio
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import AsyncMock

from conversation import ConversationCoordinator
from hass_api import Tool
from stt import SttRuntime, SttError


class FlowTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.running = True
        async def heartbeat():
            while self.running:
                await asyncio.sleep(.001)
        self.heartbeat = asyncio.create_task(heartbeat())
        self.executor = ThreadPoolExecutor(max_workers=1)
        tool = Tool(name="light", tool={"type": "function", "function": {
            "name": "light", "parameters": {"type": "object", "properties": {
                "target": {"type": "string"}}, "required": ["target"]}}},
            name_map={"target": {"Studio": ["light.studio"]}}, intent_actions={"on": {}})
        def recognize(text, language):
            if text == "accendi studio":
                return [("light", {"target": "Studio"})], ""
            return [("light", {})], ""
        self.calls = []
        async def provider(profile, audio, fmt, language):
            self.calls.append(audio)
            if audio.endswith(b"fail"):
                raise SttError("failed")
            return "accendi" if audio.startswith(b"first") else "studio"
        cfg = SttConfig(SttProfile(kind="wyoming"), SttProfile(kind="api"))
        self.runtime = SttRuntime(cfg, provider=provider)
        self.state = SimpleNamespace(tools={"light": tool}, geometry=None,
            recognizer=SimpleNamespace(get_tool_calls=recognize),
            hass=SimpleNamespace(call_service=AsyncMock()), llama_executor=self.executor,
            stt_runtime=self.runtime)
        self.coordinator = ConversationCoordinator(self.state)

    async def asyncTearDown(self):
        self.running = False
        await self.heartbeat
        self.executor.shutdown()

    def stage(self, session, turn, audio):
        self.runtime.vault.put(turn, "token-" + turn, audio, AudioFormat(), session)

    async def turn(self, session, turn, text):
        return await self.coordinator.handle(session, text, "it", turn_id=turn,
                                             audio_token="token-" + turn)

    async def test_interleaved_identical_transcriptions_correct_only_own_audio(self):
        for session in ("a", "b"):
            self.stage(session, session+"1", b"first--" + session.encode())
            self.stage(session, session+"2", b"second-" + session.encode())
        self.assertEqual((await self.turn("a", "a1", "accendi")).kind, "clarify")
        self.assertEqual((await self.turn("b", "b1", "accendi")).kind, "clarify")
        b, a = await asyncio.gather(self.turn("b", "b2", "lo studio"),
                                     self.turn("a", "a2", "lo studio"))
        self.assertEqual((a.kind, b.kind), ("accepted", "accepted"))
        self.assertEqual(self.calls.count(b"first--a"), 1)
        self.assertEqual(self.calls.count(b"second-a"), 1)
        self.assertEqual(self.calls.count(b"first--b"), 1)
        self.assertEqual(self.calls.count(b"second-b"), 1)
        self.assertLess(self.calls.index(b"first--a"), self.calls.index(b"second-a"))
        await self.turn("a", "a2", "lo studio")
        self.assertEqual(self.state.hass.call_service.await_count, 2)
        self.assertEqual(self.runtime.vault.size, 0)
        history = self.coordinator.store.get("a").history
        self.assertEqual(history[-1].user, "lo studio")
        self.assertEqual(history[-1].corrected_user, "studio")

    async def test_typed_missing_cancel_and_expiry_do_not_send(self):
        self.stage("a", "a1", b"first-a!")
        await self.turn("a", "a1", "accendi")
        result = await self.coordinator.handle("a", "lo studio", "it", turn_id="typed")
        self.assertEqual(result.issues, ["stt-fallback-missing-audio"])
        self.assertEqual(result.kind, "reply")
        self.assertEqual(self.calls, [])
        self.assertEqual(self.runtime.vault.size, 0)
        self.stage("b", "b1", b"first-b!")
        await self.turn("b", "b1", "accendi")
        result = await self.coordinator.handle("b", "annulla", "it", turn_id="cancel")
        self.assertEqual(result.kind, "cancelled")
        self.assertEqual(self.runtime.vault.size, 0)
        self.assertEqual(self.calls, [])
        self.state.hass.call_service.assert_not_called()

    async def test_secondary_failure_never_dispatches(self):
        self.stage("a", "a1", b"first-a!")
        self.stage("a", "a2", b"second-fail!")
        # Make the second recording fail.
        self.runtime.provider = self.failing_provider
        await self.turn("a", "a1", "accendi")
        result = await self.turn("a", "a2", "lo studio")
        self.assertEqual(result.kind, "reply")
        self.assertEqual(result.issues, ["stt-fallback-unavailable"])
        self.assertEqual(self.runtime.vault.size, 0)
        self.state.hass.call_service.assert_not_called()

    async def failing_provider(self, profile, audio, fmt, language):
        self.calls.append(audio)
        if b"fail" in audio:
            raise SttError("failed")
        return "accendi"

    async def test_no_fallback_and_wrong_session(self):
        self.runtime.config = SttConfig(SttProfile(kind="wyoming"))
        self.stage("a", "a1", b"first-a!")
        await self.turn("a", "a1", "accendi")
        result = await self.coordinator.handle("a", "lo studio", "it", turn_id="typed")
        self.assertEqual(result.kind, "clarify")
        self.assertEqual(self.calls, [])
        self.runtime.config = SttConfig(SttProfile(kind="wyoming"), SttProfile(kind="api"))
        self.stage("a", "secret", b"first-a!")
        result = await self.turn("b", "secret", "accendi")
        self.assertEqual(result.kind, "clarify")
        self.assertIsNone(self.coordinator.store.get("b").pending_audio)
        self.assertEqual(self.calls, [])

    async def test_cancelled_fallback_cannot_dispatch(self):
        started = asyncio.Event()
        async def blocked(*args):
            started.set()
            await asyncio.sleep(10)
        self.runtime.provider = blocked
        self.stage("a", "a1", b"first-a!")
        self.stage("a", "a2", b"second-a")
        await self.turn("a", "a1", "accendi")
        task = asyncio.create_task(self.turn("a", "a2", "lo studio"))
        await started.wait()
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        await asyncio.sleep(.01)
        self.assertEqual(self.runtime.vault.size, 0)
        self.state.hass.call_service.assert_not_called()


    async def test_ungrounded_clarifications_do_not_send_audio(self):
        for session, second in (("garbled", "la valvxyz"), ("restated", "accendi stravex")):
            self.stage(session, session+"1", b"first--a")
            self.stage(session, session+"2", b"second-a")
            await self.turn(session, session+"1", "accendi")
            result = await self.turn(session, session+"2", second)
            self.assertNotEqual(result.kind, "accepted")
        self.state.hass.call_service.assert_not_awaited()
        self.assertEqual(self.calls, [])

    async def test_clear_new_topic_and_cancel_do_not_correct(self):
        for session, second in (("new", "spegni stravex"), ("chat", "come va il tempo"), ("cancel", "annulla")):
            self.stage(session, session+"1", b"first--a")
            self.stage(session, session+"2", b"second-a")
            await self.turn(session, session+"1", "accendi")
            await self.turn(session, session+"2", second)
        self.assertEqual(self.calls, [])
        self.state.hass.call_service.assert_not_called()

    async def test_corrected_full_command_consistency(self):
        async def full(profile, audio, fmt, language):
            self.calls.append(audio)
            return "accendi" if audio.startswith(b"first") else "accendi studio"
        self.runtime.provider = full
        self.stage("a", "a1", b"first--a")
        self.stage("a", "a2", b"second-a")
        await self.turn("a", "a1", "accendi")
        result = await self.turn("a", "a2", "lo studio")
        self.assertEqual(result.kind, "accepted")
        self.assertEqual(self.state.hass.call_service.await_count, 1)

    async def test_corrected_contradiction_never_dispatches(self):
        async def conflict(profile, audio, fmt, language):
            self.calls.append(audio)
            return "accendi studio" if audio.startswith(b"first") else "spegni studio"
        self.runtime.provider = conflict
        self.stage("a", "a1", b"first--a")
        self.stage("a", "a2", b"second-a")
        await self.turn("a", "a1", "accendi")
        result = await self.turn("a", "a2", "lo studio")
        self.assertNotEqual(result.kind, "accepted")
        self.assertEqual(len(self.calls), 2)
        self.state.hass.call_service.assert_not_called()

    async def test_successful_local_restatement_does_not_send_audio(self):
        self.stage("a", "a1", b"first--a")
        self.stage("a", "a2", b"second-a")
        await self.turn("a", "a1", "accendi")
        result = await self.turn("a", "a2", "accendi studio")
        self.assertEqual(result.kind, "accepted")
        self.assertEqual(self.calls, [])
        self.assertEqual(self.runtime.vault.size, 0)
        self.state.hass.call_service.assert_awaited_once()

    async def test_two_successful_transcriptions_can_still_leave_the_target_unknown(self):
        async def transcribe(profile, audio, fmt, language):
            self.calls.append(audio)
            return "imposta la temperatura a 22 gradi" if audio.startswith(b"first") else "la valvola"

        self.runtime.provider = transcribe
        self.stage("a", "a1", b"first--a")
        self.stage("a", "a2", b"second-a")
        initial = await self.turn("a", "a1", "imposta la temperatura a 22 gradi")
        self.assertEqual(initial.kind, "clarify")
        result = await self.turn("a", "a2", "la valvola")
        self.assertEqual(result.kind, "clarify")
        self.assertEqual(result.issues, ["missing-target"])
        self.assertEqual(result.text, "In quale stanza vuoi impostare 22 gradi?")
        pending = self.coordinator.store.get("a")
        self.assertIn("valvola", pending.pending)
        self.assertIsNone(pending.pending_audio)
        self.assertEqual(self.calls, [b"first--a", b"second-a"])
        self.assertEqual(len(result.stt["latency_ms"]), 2)
        self.assertEqual(self.runtime.vault.size, 0)
        self.state.hass.call_service.assert_not_called()

    async def test_fully_typed_exchange_does_not_report_lost_audio(self):
        first = await self.coordinator.handle("a", "accendi", "it", turn_id="typed1")
        self.assertEqual(first.kind, "clarify")
        result = await self.coordinator.handle("a", "lo studio", "it", turn_id="typed2")
        self.assertEqual(result.kind, "clarify")
        self.assertNotIn("stt-fallback-missing-audio", result.issues)
        self.assertFalse(self.calls)
        self.state.hass.call_service.assert_not_called()

    async def test_garbled_typed_answer_never_sends(self):
        self.stage("a", "a1", b"first--a")
        await self.turn("a", "a1", "accendi")
        result = await self.coordinator.handle("a", "la valvxyz", "it", turn_id="typed")
        self.assertEqual(result.issues, ["no-pending-command"])
        self.assertEqual(result.kind, "reply")
        self.assertEqual(self.calls, [])
        self.state.hass.call_service.assert_not_called()


    async def test_correction_timings_are_per_request(self):
        async def provider(profile, audio, fmt, language):
            self.runtime.diagnostics.append({"stage": "other", "latency_ms": 999999})
            await asyncio.sleep(.002)
            return "accendi" if audio.startswith(b"first") else "studio"
        self.runtime.provider = provider
        for session in ("a", "b"):
            self.stage(session, session+"1", b"first--a")
            self.stage(session, session+"2", b"second-a")
            await self.turn(session, session+"1", "accendi")
        results = await asyncio.gather(*(self.turn(s, s+"2", "lo studio") for s in ("a", "b")))
        for result in results:
            self.assertEqual(result.kind, "accepted")
            self.assertEqual(len(result.stt["latency_ms"]), 2)
            self.assertTrue(all(0 <= ms < 999999 for ms in result.stt["latency_ms"]))
        self.assertEqual(self.state.hass.call_service.await_count, 2)

    async def test_corrected_conflicting_targets_and_values_are_rejected(self):
        from action_validation import compatible_correction
        self.state.tools["light"].name_map["target"]["Cucina"] = ["light.cucina"]
        self.assertFalse(compatible_correction(self.state, "accendi studio", "accendi cucina"))
        self.assertFalse(compatible_correction(self.state, "imposta studio a 22 gradi",
                                               "imposta studio a 25 gradi"))
        self.assertTrue(compatible_correction(self.state, "accendi", "accendi studio"))


    async def test_real_climate_correction_repeats_target_and_value(self):
        from test_action_validation import climate_state
        current = climate_state()
        current.hass = SimpleNamespace(call_service=AsyncMock())
        current.llama_executor = self.executor
        current.stt_runtime = self.runtime
        seen = []
        first = "imposta la temperatura della valvola dello studio a 22 gradi"
        second = "il termosifone dello studio a 22 gradi"
        def recognize(text, language, history):
            seen.append((text, history))
            if text == first or "vola" in text:
                return [("temperature", {"stanza": "Studio", "temperatura": 22})], ""
            return [], ""
        current.recognizer = SimpleNamespace(get_tool_calls_with_history=recognize)
        self.state = current
        self.coordinator = ConversationCoordinator(current)
        async def provider(profile, audio, fmt, language):
            return first if audio.startswith(b"first") else second
        self.runtime.provider = provider
        self.stage("a", "a1", b"first--a")
        self.stage("a", "a2", b"second-a")
        initial = await self.turn("a", "a1", "imposta la temperatura della vola a 22 gradi")
        self.assertEqual(initial.kind, "clarify")
        result = await self.turn("a", "a2", "lo studio")
        self.assertEqual(result.kind, "accepted", result.issues)
        self.assertEqual(seen[-1][0], first)
        self.assertTrue(any(t["user"] == first and t["kind"] == "clarify" for t in seen[-1][1]))
        self.assertTrue(any(t["user"] == second for t in seen[-1][1]))
        history = self.coordinator.store.get("a").history
        self.assertEqual(history[0].corrected_user, first)
        self.assertEqual(history[1].corrected_user, second)
        current.hass.call_service.assert_awaited_once()

    async def test_corrected_missing_target_or_unit_is_combined_once(self):
        from action_validation import compatible_correction, corrected_command
        from test_action_validation import climate_state
        state = climate_state()
        cases = (
            ("imposta 22 gradi", "il termosifone dello studio a 22 gradi",
             "imposta il termosifone dello studio a 22 gradi"),
            ("imposta la valvola dello studio", "il termosifone dello studio a 22 gradi",
             "imposta la valvola dello studio a 22 gradi"),
        )
        for first, second, expected in cases:
            self.assertTrue(compatible_correction(state, first, second))
            self.assertEqual(corrected_command(state, first, second), expected)

    async def test_corrected_negation_and_domain_conflicts_refused(self):
        from action_validation import compatible_correction
        for first, second in (
            ("non accendi studio", "accendi studio"),
            ("se accendi studio", "accendi studio"),
            ("accendi valvola studio", "accendi luce studio"),
        ):
            self.assertFalse(compatible_correction(self.state, first, second), (first, second))
        async def provider(profile, audio, fmt, language):
            return "non accendi studio" if audio.startswith(b"first") else "accendi studio"
        self.runtime.provider = provider
        self.stage("a", "a1", b"first--a")
        self.stage("a", "a2", b"second-a")
        await self.turn("a", "a1", "accendi")
        result = await self.turn("a", "a2", "lo studio")
        self.assertNotEqual(result.kind, "accepted")
        self.state.hass.call_service.assert_not_called()


class TransportTests(unittest.IsolatedAsyncioTestCase):
    async def test_wyoming_pcm_round_trip(self):
        from wyoming.event import async_read_event, async_write_event
        from wyoming.asr import Transcribe, Transcript
        from wyoming.audio import AudioStart, AudioChunk, AudioStop
        from stt import transcribe
        received = []
        async def handler(reader, writer):
            try:
                while (event := await async_read_event(reader)) is not None:
                    if Transcribe.is_type(event.type):
                        received.append(Transcribe.from_event(event).language)
                    elif AudioChunk.is_type(event.type):
                        received.append(AudioChunk.from_event(event).audio)
                    elif AudioStop.is_type(event.type):
                        await async_write_event(Transcript("test locale").event(), writer)
                        break
            finally:
                writer.close()
                await writer.wait_closed()
        server = await asyncio.start_server(handler, "127.0.0.1", 0)
        async with server:
            port = server.sockets[0].getsockname()[1]
            profile = SttProfile.parse({"kind": "wyoming", "endpoint": f"tcp://127.0.0.1:{port}"})
            result = await transcribe(profile, b"abcd" * 5000, AudioFormat(), "it")
        self.assertEqual(result, "test locale")
        self.assertEqual(received[0], "it")
        self.assertEqual(b"".join(received[1:]), b"abcd" * 5000)

    async def test_deepseek_multipart(self):
        from aiohttp import web
        from stt import transcribe
        import wave, io
        seen = {}
        async def handler(request):
            seen["authorization"] = request.headers.get("Authorization")
            fields = await request.post()
            seen["fields"] = set(fields.keys())
            with wave.open(io.BytesIO(fields["file"].file.read())) as wav:
                seen["format"] = (wav.getframerate(), wav.getsampwidth(), wav.getnchannels())
                seen["pcm"] = wav.readframes(wav.getnframes())
            return web.json_response({"text": "termosifone"})
        app = web.Application()
        app.router.add_post("/v1/tools/asr", handler)
        runner = web.AppRunner(app)
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        try:
            port = site._server.sockets[0].getsockname()[1]
            profile = SttProfile.parse({"kind": "api", "protocol": "deepseek",
                                        "endpoint": f"http://127.0.0.1:{port}/v1", "api_key": "test-only"})
            self.assertEqual(await transcribe(profile, b"abcd", AudioFormat(), "it"), "termosifone")
            self.assertEqual(seen, {"authorization": "Bearer test-only", "fields": {"file"},
                                    "format": (16000, 2, 1), "pcm": b"abcd"})
        finally:
            await runner.cleanup()

    async def test_stt_protocol_validation_and_legacy(self):
        legacy = SttProfile.parse({"kind": "api", "endpoint": "https://example.com/v1", "model": "m"})
        self.assertEqual(legacy.protocol, "openai")
        with self.assertRaises(ValueError):
            SttProfile.parse({"kind": "api", "protocol": "unknown", "endpoint": "https://example.com", "model": "m"})
        with self.assertRaises(ValueError):
            SttProfile.parse({"kind": "api", "protocol": "openai", "endpoint": "https://example.com"})
        with self.assertRaises(ValueError):
            SttConfig.parse("local", {"kind": "api", "protocol": "deepseek", "endpoint": "https://api.deepseek.com"})

    async def test_openai_multipart_and_failure(self):
        from aiohttp import web
        from stt import transcribe
        import wave, io
        seen = {}
        async def handler(request):
            seen["authorization"] = request.headers.get("Authorization")
            fields = await request.post()
            seen["model"] = fields["model"]
            seen["lang"] = [(k, v) for k, v in fields.items() if k.startswith("language")]
            with wave.open(io.BytesIO(fields["file"].file.read())) as wav:
                seen["pcm"] = wav.readframes(wav.getnframes())
            if not any(seen["pcm"]):
                return web.json_response({"text": ""})
            return web.json_response([] if seen["pcm"] == b"bad!" else {"text": "test remoto simulato"})
        app = web.Application()
        app.router.add_post("/v1/audio/transcriptions", handler)
        runner = web.AppRunner(app)
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        try:
            port = site._server.sockets[0].getsockname()[1]
            profile = SttProfile.parse({"kind": "api", "endpoint": f"http://127.0.0.1:{port}/v1",
                                        "model": "fixture", "api_key": "test-only"})
            self.assertEqual(await transcribe(profile, b"abcd", AudioFormat(), "it"),
                             "test remoto simulato")
            self.assertEqual(seen, {"authorization": "Bearer test-only", "model": "fixture", "pcm": b"abcd",
                                    "lang": [("language", "it")]})
            from dataclasses import replace
            profile = replace(profile, model="gpt-transcribe")
            for locale in ("en_US", "it-IT"):
                await transcribe(profile, b"abcd", AudioFormat(), locale)
                self.assertEqual(seen["lang"], [("languages[]", locale[:2])])
            self.assertEqual(await transcribe(profile, bytes(4), AudioFormat(), "it", probe=True), "")
            with self.assertRaises(SttError):
                await transcribe(profile, bytes(4), AudioFormat(), "it")
            with self.assertRaises(SttError):
                await transcribe(profile, b"bad!", AudioFormat(), "it")
        finally:
            await runner.cleanup()


class BridgeTests(unittest.IsolatedAsyncioTestCase):
    async def test_wyoming_bridge_events_bind_expected_session(self):
        from intent_server import ScriptAgentEventHandler
        from wyoming.asr import Transcribe, Transcript
        from wyoming.audio import AudioStart, AudioChunk, AudioStop
        seen = []
        async def provider(profile, audio, fmt, language):
            seen.append((audio, language))
            return "accendi"
        runtime = SttRuntime(SttConfig(SttProfile(kind="wyoming"), SttProfile(kind="api")),
                             provider=provider)
        handler = object.__new__(ScriptAgentEventHandler)
        handler.state = SimpleNamespace(stt_runtime=runtime)
        handler._speech, handler._audio = None, bytearray()
        handler.write_event = AsyncMock()
        context = {"script_agent_audio": 1, "conversation_id": "session-a",
                   "turn_id": "turn-a", "audio_token": "token-a"}
        for event in (Transcribe(language="it", context=context).event(),
                      AudioStart(16000, 2, 1).event(),
                      AudioChunk(16000, 2, 1, b"abcd").event(), AudioStop().event()):
            self.assertTrue(await handler._handle_event(event))
        reply = handler.write_event.await_args.args[0]
        self.assertEqual(Transcript.from_event(reply).text, "accendi")
        self.assertEqual(seen, [(b"abcd", "it")])
        self.assertFalse(runtime.vault.bind("session-b", "turn-a", "token-a"))
        self.assertTrue(runtime.vault.bind("session-a", "turn-a", "token-a"))

    async def test_task_and_session_ownership(self):
        import importlib.util
        import sys
        from pathlib import Path
        path = (Path(__file__).resolve().parents[2] /
                "home-assistant/custom_components/script_agent_bridge/correlation.py")
        spec = importlib.util.spec_from_file_location("script_agent_bridge_correlation", path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = mod
        spec.loader.exec_module(mod)
        ref = mod.new_reference("session-a")
        mod.current.set(ref)
        async def child():
            return mod.claim("session-a")
        self.assertIsNone(await asyncio.create_task(child()))
        self.assertIsNone(mod.claim("session-b"))
        self.assertIs(mod.claim("session-a"), ref)
        self.assertIsNone(mod.claim("session-a"))


class SettingsTests(unittest.TestCase):
    def test_credentials_and_audio_consent(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from providers import ProviderConfig
        from test_conversation import fixture
        from web_server import make_web_server
        with TemporaryDirectory() as tmp:
            state = fixture()
            state.session_ttl, state.session_turns = 900, 12
            state.provider_path = Path(tmp) / "providers.json"
            config = {"mode": "hybrid", "stt": {
                "primary": {"kind": "wyoming", "endpoint": "tcp://localhost:10300"},
                "fallback": {"kind": "api", "endpoint": "https://example.com/v1",
                             "model": "fixture", "api_key": "test-only-key"}}}
            ProviderConfig.parse(config).save(state.provider_path)
            state.stt_runtime = SttRuntime(ProviderConfig.load(state.provider_path).stt)
            state.recognizer.ready = True
            client = make_web_server(state, Path(__file__).parents[1] / "src/benchmark.yaml").test_client()
            status = client.get("/status")
            self.assertEqual(status.status_code, 200)
            client.environ_base["HTTP_X_ADMIN_CSRF"] = status.headers["X-Admin-CSRF"]
            try:
                response = client.get("/settings/providers").json
                self.assertNotIn("test-only-key", str(response))
                self.assertTrue(response["config"]["stt"]["fallback"]["has_key"])
                config["stt"]["fallback"].pop("api_key")
                saved = client.post("/settings/providers", json={
                    "revision": response["revision"], "config": config})
                self.assertEqual(saved.status_code, 200)
                self.assertEqual(ProviderConfig.load(state.provider_path).stt.fallback.api_key,
                                 "test-only-key")
                legacy = {key: value for key, value in config.items() if key != "stt"}
                old_client = client.post("/settings/providers", json={
                    "revision": saved.json["revision"], "config": legacy})
                self.assertEqual(old_client.status_code, 200)
                self.assertEqual(ProviderConfig.load(state.provider_path).stt.fallback.api_key,
                                 "test-only-key")
                malformed = client.post("/settings/providers", json={
                    "revision": old_client.json["revision"], "config": {**legacy, "stt": []}})
                self.assertEqual(malformed.status_code, 400)
                saved = old_client
                config["stt"]["fallback"]["endpoint"] = "https://other.example/v1"
                saved = client.post("/settings/providers", json={
                    "revision": saved.json["revision"], "config": config})
                self.assertEqual(saved.status_code, 200)
                self.assertEqual(ProviderConfig.load(state.provider_path).stt.fallback.api_key, "")
                self.assertEqual(client.post("/test/stt").status_code, 400)
                self.assertEqual(client.get("/test/stt/diagnostics").json, {"events": []})
            finally:
                state.llama_executor.shutdown()


class TimeoutTests(unittest.IsolatedAsyncioTestCase):
    async def test_api_timeout_is_sanitized(self):
        from aiohttp import web
        from stt import transcribe
        async def slow(request):
            await asyncio.sleep(1.3)
            return web.json_response({"text": "late"})
        app = web.Application()
        app.router.add_post("/v1/audio/transcriptions", slow)
        runner = web.AppRunner(app)
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        try:
            port = site._server.sockets[0].getsockname()[1]
            profile = SttProfile.parse({"kind": "api", "endpoint": f"http://127.0.0.1:{port}/v1",
                                        "model": "fixture", "timeout": 1})
            with self.assertRaises(SttError):
                await transcribe(profile, b"abcd", AudioFormat(), "it")
        finally:
            await runner.cleanup()

    async def test_primary_without_fallback_never_retains_audio(self):
        async def provider(*args):
            return "test"
        runtime = SttRuntime(SttConfig(SttProfile(kind="api")), provider=provider)
        self.assertEqual(await runtime.primary("turn", "token", b"abcd", AudioFormat(), "it", "session"),
                         "test")
        self.assertEqual(runtime.vault.size, 0)
        self.assertEqual(len(runtime.diagnostics), 1)


class HaShapeTests(unittest.IsolatedAsyncioTestCase):
    async def test_real_bridge_uses_chat_session_context_shape(self):
        import importlib.util
        import sys
        import types
        from contextvars import ContextVar
        from pathlib import Path
        from unittest.mock import patch
        from wyoming.asr import Transcribe, Transcript
        root = Path(__file__).resolve().parents[2] / "home-assistant/custom_components/script_agent_bridge"
        package = types.ModuleType("test_bridge_component")
        package.__path__ = [str(root)]
        ha = types.ModuleType("homeassistant")
        components = types.ModuleType("homeassistant.components")
        constants = types.ModuleType("homeassistant.const")
        constants.CONF_HOST, constants.CONF_PORT = "host", "port"
        helpers = types.ModuleType("homeassistant.helpers")
        chat_session = SimpleNamespace(current_session=ContextVar("ha_session", default=None))
        helpers.chat_session = chat_session
        components.stt = SimpleNamespace(
            SpeechToTextEntity=object,
            SpeechAudioProcessing=lambda *, requires_external_vad, prefers_auto_gain_enabled,
                prefers_noise_reduction_enabled: (requires_external_vad, prefers_auto_gain_enabled,
                                                  prefers_noise_reduction_enabled),
            AudioFormats=SimpleNamespace(WAV="wav"), AudioCodecs=SimpleNamespace(PCM="pcm"),
            AudioBitRates=SimpleNamespace(BITRATE_16=16),
            AudioSampleRates=SimpleNamespace(SAMPLERATE_16000=16000),
            AudioChannels=SimpleNamespace(CHANNEL_MONO=1),
            SpeechResult=lambda text, result: (text, result),
            SpeechResultState=SimpleNamespace(SUCCESS="success", ERROR="error"))
        sent = []
        class Client:
            def __init__(self, *args, **kwargs): pass
            async def __aenter__(self): return self
            async def __aexit__(self, *args): pass
            async def write_event(self, event): sent.append(event)
            async def read_event(self): return Transcript("test").event()
        modules = {"test_bridge_component": package, "homeassistant": ha,
                   "homeassistant.components": components, "homeassistant.const": constants,
                   "homeassistant.helpers": helpers}
        def load(name):
            spec = importlib.util.spec_from_file_location("test_bridge_component."+name, root/(name+".py"))
            module = importlib.util.module_from_spec(spec)
            sys.modules[spec.name] = module
            spec.loader.exec_module(module)
            return module
        with patch.dict(sys.modules, modules):
            correlation = load("correlation")
            bridge = load("stt")
            bridge.AsyncTcpClient = Client
            entity = bridge.BridgeStt(SimpleNamespace(entry_id="entry", data={"host": "local", "port": 1}))
            async def audio():
                yield b"abcd"
            async def run(session):
                chat_session.current_session.set(session)
                result = await entity.async_process_audio_stream(SimpleNamespace(language="it"), audio())
                self.assertEqual(result, ("test", "success"))
                return correlation.claim(session.conversation_id) if session else correlation.claim("a")
            ref = await asyncio.create_task(run(SimpleNamespace(conversation_id="a")))
            await asyncio.sleep(.01)
            self.assertEqual(ref.conversation_id, "a")
            context = Transcribe.from_event(sent[0]).context
            self.assertEqual(context["conversation_id"], "a")
            self.assertEqual(context["turn_id"], ref.turn_id)
            sent.clear()
            self.assertIsNone(await asyncio.create_task(run(None)))
            context = Transcribe.from_event(sent[0]).context
            self.assertNotIn("conversation_id", context)
            self.assertIsNone(correlation.new_reference(None))
            with patch.object(correlation.asyncio, "current_task", return_value=None):
                self.assertIsNone(correlation.new_reference("a"))
            await asyncio.sleep(.01)

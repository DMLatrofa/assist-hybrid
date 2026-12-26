import asyncio
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import AsyncMock

from wyoming.asr import Transcript
from wyoming.handle import Handled

from conversation import ConversationCoordinator, SessionStore
from diagnostics import Diagnostics
from intent_server import ScriptAgentEventHandler
from stt import AudioFormat, SttConfig, SttProfile, SttRuntime
from test_action_validation import climate_state
from test_conversation import fixture as light_state


class ClarificationTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.state = climate_state()
        self.state.hass = SimpleNamespace(call_service=AsyncMock())
        self.state.llama_executor = ThreadPoolExecutor(max_workers=1)
        self.addCleanup(self.state.llama_executor.shutdown)
        self.model_inputs = []
        self.audio_inputs = []
        self.first_transcript = "imposta la temperatura a 22 gradi"
        self.second_transcript = "la valvola"

        def recognize(text, language, history):
            self.model_inputs.append(text)
            room = "Studio Hobby" if "hobby" in text.casefold() else "Studio"
            return [("temperature", {"stanza": room, "temperatura": 22})], ""

        async def transcribe(profile, audio, fmt, language):
            self.audio_inputs.append(audio)
            return self.first_transcript if audio.startswith(b"first") else self.second_transcript

        self.state.recognizer = SimpleNamespace(get_tool_calls_with_history=recognize)
        self.state.stt_runtime = SttRuntime(
            SttConfig(SttProfile(kind="wyoming"), SttProfile(kind="api")), provider=transcribe)
        self.coordinator = ConversationCoordinator(self.state)
        self.wakeup = asyncio.create_task(self.pulse())
        self.addAsyncCleanup(self.stop_pulse)

    async def pulse(self):
        while True:
            await asyncio.sleep(.001)

    async def stop_pulse(self):
        self.wakeup.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await self.wakeup

    async def turn(self, session, turn, text, audio=None):
        token = f"token-{turn}"
        if audio:
            self.state.stt_runtime.vault.put(turn, token, audio, AudioFormat(), session)
        return await self.coordinator.handle(session, text, "it", turn_id=turn,
                                             audio_token=token if audio else None)

    async def open_clarification(self, session):
        await self.turn(session, f"{session}-first", "Mettiamo 22 gradi", b"first---")
        return await self.turn(session, f"{session}-second", "la valvola", b"second--")

    async def test_api_audio_correction_cannot_drop_half_a_degree(self):
        self.second_transcript = "la valvola dello Studio"
        first = await self.turn("half", "first", "Imposta 22 gradi e mezzo", b"first---")
        self.assertEqual(first.kind, "clarify")
        second = await self.turn("half", "second", "la valvola", b"second--")
        self.assertIn("clarification-conflict", second.issues)
        self.assertEqual(self.audio_inputs, [b"first---", b"second--"])
        self.state.hass.call_service.assert_not_awaited()

    def phone_sender(self):
        # A fresh handler per turn, as on separate Wyoming connections.
        self.state.model_rebuilding = threading.Event()
        self.state.diagnostics = Diagnostics()
        self.state.recognizer.ready = True
        props = self.state.tools["temperature"].tool["function"]["parameters"]["properties"]
        props["temperatura"] = {"type": "number", "minimum": 10, "maximum": 35}
        vault = self.state.stt_runtime.vault

        async def send(turn, text):
            token = "audio-" + turn
            context = dict(conversation_id="phone", turn_id=turn,
                           audio_token=token, script_agent_audio=1)
            vault.put(turn, token, b"sample", AudioFormat(), "phone")
            handler = object.__new__(ScriptAgentEventHandler)
            handler.state = self.state
            handler.write_event = AsyncMock()
            await handler._handle_event(Transcript(text=text, language="it", context=context).event())
            reply = Handled.from_event(handler.write_event.await_args.args[0])
            self.assertEqual(reply.context["conversation_id"], "phone")
            return reply
        return send

    async def test_wyoming_room_reminder_reopens_mic_only_until_action_is_explicit(self):
        self.state.provider_config = SimpleNamespace(tools=SimpleNamespace(kind="gemma"))
        send = self.phone_sender()
        dispatch = self.state.hass.call_service
        for key, phrase in (("first", "e ti lo studio a 22 gradi"), ("room", "Lo studio.")):
            prompt = await send(key, phrase)
            self.assertTrue(prompt.continue_conversation)
            self.assertIn("studio", prompt.text.casefold())
            self.assertIn("22", prompt.text)
            dispatch.assert_not_called()
        self.assertFalse((await send("setting", "Imposta 22 gradi.")).continue_conversation)
        dispatch.assert_awaited_once()
        self.assertEqual(dispatch.await_args.kwargs["service_data"]["variables"],
                         {"stanza": "studio", "temperatura": 22})
        self.assertEqual(self.state.stt_runtime.vault.size, 0)
        self.assertEqual(self.audio_inputs, [])

    async def test_wyoming_value_changes_keep_the_room_after_the_mic_closes(self):
        send = self.phone_sender()
        vault = self.state.stt_runtime.vault
        self.assertTrue((await send("first", "Mettiamo a 22 gradi.")).continue_conversation)
        self.assertFalse((await send("room", "Lo studio.")).continue_conversation)
        self.assertFalse((await send("change", "e a 21 gradi.")).continue_conversation)
        dispatch = self.state.hass.call_service
        self.assertEqual(dispatch.await_count, 2)
        question = await send("confirm", "a 20 gradi")
        self.assertTrue(question.continue_conversation)
        self.assertIn("studio", question.text.casefold())
        self.assertIn("20", question.text)
        self.assertEqual(dispatch.await_count, 2)
        event = self.state.diagnostics.snapshot()[0]
        self.assertIn("confirm-value-revision", event["issues"])
        self.assertNotIn("studio", str(event).casefold())
        self.assertFalse((await send("answer", "Sì.")).continue_conversation)
        self.assertEqual([call.kwargs["service_data"]["variables"]
                          for call in dispatch.await_args_list],
                         [{"stanza": "studio", "temperatura": t} for t in (22, 21, 20)])
        self.assertEqual(self.audio_inputs, [])
        self.assertEqual(vault.size, 0)

    async def test_third_turn_resolves_only_its_own_pending_command_and_never_resends_audio(self):
        for session, command, suffix in (("a", "Mettiamo 22 gradi", b"a"),
                                         ("b", "Imposta la temperatura a 22 gradi", b"b")):
            first = await self.turn(session, f"{session}-first", command, b"first--" + suffix)
            self.assertEqual(first.kind, "clarify")
            self.assertEqual(first.text, "In quale stanza vuoi impostare 22 gradi?")
        self.assertEqual(self.model_inputs, [])
        for session, suffix in (("b", b"b"), ("a", b"a")):
            second = await self.turn(session, f"{session}-second", "la valvola", b"second-" + suffix)
            self.assertEqual(second.kind, "clarify")
            self.assertEqual(second.issues, ["missing-target"])
            self.assertIn("valvola", self.coordinator.store.get(session).pending)
            self.assertIsNone(self.coordinator.store.get(session).pending_audio)
            duplicate = await self.turn(session, f"{session}-second", "la valvola")
            self.assertEqual(duplicate.stt, second.stt)
        self.assertEqual(self.audio_inputs, [b"first--b", b"second-b", b"first--a", b"second-a"])
        self.assertEqual(self.model_inputs, [])
        self.state.hass.call_service.assert_not_called()
        foreign = await self.turn("new", "foreign", "lo Studio")
        self.assertNotEqual(foreign.kind, "accepted")
        for session, room, expected in (("a", "lo Studio", "studio"),
                                        ("b", "lo Studio Hobby", "studio_hobby")):
            result = await self.turn(session, f"{session}-third", room, b"third---")
            self.assertEqual(result.kind, "accepted", result.issues)
            self.assertEqual(result.calls[0].variables, {"stanza": expected, "temperatura": 22})
            self.assertIn("valvola", self.model_inputs[-1])
            self.assertIsNone(self.coordinator.store.get(session).pending)
            await self.turn(session, f"{session}-third", room)
        self.assertEqual(self.state.hass.call_service.await_count, 2)
        self.assertEqual(len(self.audio_inputs), 4)
        self.assertEqual(self.state.stt_runtime.vault.size, 0)

    async def test_same_text_flow_without_fallback_configured(self):
        self.state.stt_runtime.config = SttConfig(SttProfile(kind="wyoming"))
        first = await self.turn("offline", "first", "Mettiamo 22 gradi")
        second = await self.turn("offline", "second", "la valvola")
        third = await self.turn("offline", "third", "lo Studio")
        self.assertEqual([first.kind, second.kind, third.kind], ["clarify", "clarify", "accepted"])
        self.assertEqual(self.audio_inputs, [])
        self.assertIn("valvola", self.model_inputs[-1])
        self.state.hass.call_service.assert_awaited_once()

    async def test_cancel_topic_change_and_expiry_clear_the_pending_intent(self):
        clock = [0]
        self.coordinator = ConversationCoordinator(self.state, SessionStore(ttl=10, clock=lambda: clock[0]))
        for session, change in (("cancel", "annulla"), ("topic", "come va il tempo"), ("expired", None)):
            self.assertEqual((await self.open_clarification(session)).kind, "clarify")
            if change:
                await self.turn(session, f"{session}-change", change)
            else:
                clock[0] += 10
            result = await self.turn(session, f"{session}-third", "lo Studio")
            self.assertNotEqual(result.kind, "accepted")
            self.assertIsNone(self.coordinator.store.get(session).pending)
        self.state.hass.call_service.assert_not_called()
        self.assertEqual(len(self.audio_inputs), 6)

    async def test_expiry_discards_an_unused_recording_without_replay(self):
        clock = [0]
        self.coordinator = ConversationCoordinator(self.state, SessionStore(ttl=10, clock=lambda: clock[0]))
        await self.turn("a", "a-first", "Mettiamo 22 gradi", b"first---")
        self.assertEqual(self.state.stt_runtime.vault.size, 8)
        clock[0] += 10
        await self.turn("a", "a-after-expiry", "lo Studio", b"second--")
        self.assertEqual(self.audio_inputs, [])
        self.assertEqual(self.state.stt_runtime.vault.size, 0)
        self.state.hass.call_service.assert_not_called()

    async def test_single_valve_cannot_become_whole_room_with_multiple_climate_devices(self):
        self.state.geometry.entity_areas["climate.second"] = "studio"
        for session, reply in (("partial", "lo Studio"), ("restated", "imposta 22 gradi nello Studio")):
            second = await self.open_clarification(session)
            self.assertEqual(second.kind, "clarify")
            result = await self.turn(session, f"{session}-third", reply, b"third---")
            self.assertIn("target-granularity", result.issues)
        self.state.hass.call_service.assert_not_called()
        self.assertEqual(len(self.audio_inputs), 4)
        self.assertEqual(self.state.stt_runtime.vault.size, 0)

    async def test_conflicting_local_value_requires_a_full_command(self):
        await self.turn("local", "first", "Mettiamo 22 gradi", b"first---")
        result = await self.turn("local", "second", "la valvola dello Studio a 23 gradi", b"second--")
        self.assertEqual(result.issues, ["clarification-conflict"])
        self.assertIn("confermare il comando completo", result.text)
        self.assertNotEqual((await self.turn("local", "third", "lo Studio")).kind, "accepted")
        self.assertEqual(self.audio_inputs, [])
        self.assertEqual(self.state.stt_runtime.vault.size, 0)
        self.state.hass.call_service.assert_not_called()

    async def test_corrected_values_cannot_override_the_other_recording_or_local_value(self):
        samples = (("both", "imposta 22 gradi", "la valvola a 23 gradi"),
                   ("local", "imposta 23 gradi", "la valvola"))
        for session, first, second in samples:
            self.first_transcript, self.second_transcript = first, second
            result = await self.open_clarification(session)
            self.assertEqual(result.issues, ["clarification-conflict"])
            self.assertIsNone(self.coordinator.store.get(session).pending)
            self.assertNotEqual((await self.turn(session, f"{session}-third", "lo Studio")).kind, "accepted")
        self.assertEqual(len(self.audio_inputs), 4)
        self.assertEqual(self.state.stt_runtime.vault.size, 0)
        self.state.hass.call_service.assert_not_called()

    async def test_correction_cannot_change_single_device_to_plural_or_the_reverse(self):
        self.state.geometry.entity_areas["climate.second"] = "studio"
        for session, original, corrected in (("singular", "la valvola", "le valvole"),
                                             ("plural", "le valvole", "la valvola")):
            self.second_transcript = corrected
            await self.turn(session, f"{session}-first", "Mettiamo 22 gradi", b"first---")
            result = await self.turn(session, f"{session}-second", original, b"second--")
            self.assertEqual(result.issues, ["clarification-conflict"])
            self.assertNotEqual((await self.turn(session, f"{session}-third", "lo Studio")).kind,
                                "accepted")
        self.assertEqual(len(self.audio_inputs), 4)
        self.assertEqual(self.state.stt_runtime.vault.size, 0)
        self.state.hass.call_service.assert_not_called()

    async def test_recognizing_a_room_cannot_remove_an_alternative_value_or_unsupported_unit(self):
        self.second_transcript = "lo Studio"
        for session, command in (("alternative", "Imposta 20 o 22 gradi"),
                                 ("unsupported", "Imposta 22 gradi Fahrenheit")):
            initial = await self.turn(session, f"{session}-first", command, b"first---")
            self.assertNotEqual(initial.kind, "accepted")
            result = await self.turn(session, f"{session}-second", "lo Studio", b"second--")
            self.assertNotEqual(result.kind, "accepted")
        self.assertEqual(self.state.stt_runtime.vault.size, 0)
        self.state.hass.call_service.assert_not_called()

    async def test_request_to_avoid_an_action_is_not_rewritten_as_a_command(self):
        runtime = self.state.stt_runtime
        self.state = light_state()
        self.addCleanup(self.state.llama_executor.shutdown)
        self.state.stt_runtime = runtime
        self.coordinator = ConversationCoordinator(self.state)
        self.first_transcript, self.second_transcript = "accendi", "studio"
        first = await self.turn("avoid", "avoid-first", "Evita di accendere Studio", b"first---")
        second = await self.turn("avoid", "avoid-second", "lo Studio", b"second--")
        self.assertNotEqual(first.kind, "accepted")
        self.assertNotEqual(second.kind, "accepted")
        self.assertEqual(self.audio_inputs, [])
        self.assertEqual(self.state.stt_runtime.vault.size, 0)
        self.state.hass.call_service.assert_not_called()

    async def test_qualified_cancellation_and_new_imperative_never_trigger_fallback(self):
        self.state.recognizer.get_tool_calls_with_history = lambda *args: ([], "")
        for session, text, kind in (("cancel-all", "annulla tutto", "cancelled"),
                                    ("new-command", "apri il garage", "reply")):
            await self.turn(session, f"{session}-first", "accendi", b"first---")
            result = await self.turn(session, f"{session}-second", text, b"second--")
            self.assertEqual(result.kind, kind)
            self.assertIsNone(self.coordinator.store.get(session).pending)
        self.assertEqual(self.audio_inputs, [])
        self.assertEqual(self.state.stt_runtime.vault.size, 0)
        self.state.hass.call_service.assert_not_called()

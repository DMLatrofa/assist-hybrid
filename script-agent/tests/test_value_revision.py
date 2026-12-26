import unittest
from dataclasses import asdict
from itertools import count
from types import SimpleNamespace
from unittest.mock import AsyncMock

from conversation import ConversationCoordinator, SessionStore
from hass_api import SatelliteInfo
from stt import AudioFormat, SttConfig, SttProfile, SttRuntime
from test_action_validation import climate_state, tool
from test_phase7_planning import InlineExecutor


class ValueRevisionTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.state = climate_state()
        temperature = self.state.tools["temperature"]
        temperature.tool["function"]["parameters"]["properties"]["temperatura"] = {
            "type": "number", "minimum": 10, "maximum": 35
        }
        self.state.hass = SimpleNamespace(call_service=AsyncMock())
        self.state.llama_executor = InlineExecutor()
        self.model_inputs = []
        self.model_histories = []
        self.turn_ids = count()

        def recognize(text, language, history):
            self.model_inputs.append(text)
            self.model_histories.append(history)
            lower = text.casefold()
            if "studio" in lower:
                room = "Studio Hobby" if "studio hobby" in lower else "Studio"
                for value in (21, 22):
                    if f"{value} gradi" in lower:
                        return [("temperature", {"stanza": room, "temperatura": value})], ""
            if "sala" in lower and "50%" in lower:
                return [("lights", {"target": "Sala", "action": "on", "brightness": 50})], ""
            return [], ""

        self.state.recognizer = SimpleNamespace(get_tool_calls_with_history=recognize)
        self.coordinator = ConversationCoordinator(self.state)

    async def turn(self, text, session="a", *, dry_run=False, turn_id=None):
        return await self.coordinator.handle(session, text, "it",
                                             dry_run=dry_run, turn_id=turn_id or str(next(self.turn_ids)))

    async def set_study(self, session="a", *, dry_run=False):
        question = await self.turn("Mettiamo a 22 gradi", session, dry_run=dry_run)
        self.assertEqual(question.kind, "clarify")
        result = await self.turn("lo studio", session, dry_run=dry_run)
        self.assertEqual(result.kind, "action" if dry_run else "accepted", result.issues)
        return result

    def dispatched_temperatures(self):
        return [call.kwargs["service_data"]["variables"]["temperatura"]
                for call in self.state.hass.call_service.await_args_list]

    async def test_connected_value_revises_last_action_without_the_model(self):
        await self.set_study()
        result = await self.turn("e a 21 gradi.")
        self.assertEqual(result.kind, "accepted", result.issues)
        self.assertEqual(result.targets, ("studio",))
        self.assertEqual(result.calls[0].script_id, "script.temperature")
        self.assertEqual(result.calls[0].variables, {"stanza": "studio", "temperatura": 21})
        self.assertEqual(self.dispatched_temperatures(), [22, 21])
        self.assertEqual(len(self.model_inputs), 1)

    async def test_interleaved_studios_and_spoken_decimal_values(self):
        await self.set_study("a")
        await self.turn("Mettiamo a 22 gradi", "b")
        await self.turn("lo studio Hobby", "b")
        a = await self.turn("E a ventuno gradi.", "a")
        b = await self.turn("e a 20,5 gradi", "b")
        self.assertEqual((a.kind, b.kind), ("accepted", "accepted"))
        self.assertEqual(a.calls[0].variables, {"stanza": "studio", "temperatura": 21})
        self.assertEqual(b.calls[0].variables, {"stanza": "studio_hobby", "temperatura": 20.5})
        self.assertEqual(len(self.model_inputs), 2)

    async def test_confirmation_cannot_follow_an_expired_session_or_a_changed_satellite(self):
        now = [0]
        self.coordinator = ConversationCoordinator(self.state, SessionStore(ttl=45, clock=lambda: now[0]))
        for session in ("expired", "different-device"):
            await self.set_study(session)
            self.assertEqual((await self.turn("a 21 gradi", session)).kind, "clarify")
        other = await self.coordinator.handle("different-device", "sì", "it",
                                              satellite=SatelliteInfo(device_id="other"))
        self.assertNotEqual(other.kind, "accepted")
        now[0] += 46
        self.assertNotEqual((await self.turn("sì", "expired")).kind, "accepted")
        self.assertEqual(self.dispatched_temperatures(), [22, 22])

    async def test_question_and_unconnected_value_require_confirmation_once(self):
        for i, revision in enumerate(("E a 21 gradi?", "a 21 gradi", "21 gradi")):
            with self.subTest(revision=revision):
                session = f"confirmation-{i}"
                await self.set_study(session)
                question = await self.turn(revision, session)
                self.assertEqual(question.kind, "clarify", question.issues)
                self.assertIn("Studio", question.text)
                self.assertIn("21", question.text)
                self.assertEqual(question.calls, [])
                self.assertNotIn("temperature", asdict(question))
                self.assertEqual(self.dispatched_temperatures(), [22, 21] * i + [22])
                turn_id = f"yes-{i}"
                result = await self.turn("Sì.", session, turn_id=turn_id)
                self.assertEqual(result.kind, "accepted", result.issues)
                await self.turn("Sì.", session, turn_id=turn_id)
                repeat = await self.turn("Sì.", session)
                self.assertNotEqual(repeat.kind, "accepted")
                self.assertEqual(self.dispatched_temperatures(), [22, 21] * (i + 1))
                self.assertEqual(len(self.model_inputs), i + 1)

    async def test_cancellation_consumes_confirmation(self):
        for i, cancellation in enumerate(("no", "annulla")):
            with self.subTest(cancellation=cancellation):
                session = f"cancel-{i}"
                await self.set_study(session)
                self.assertEqual((await self.turn("a 21 gradi", session)).kind, "clarify")
                self.assertEqual((await self.turn(cancellation, session)).kind, "cancelled")
                self.assertNotEqual((await self.turn("sì", session)).kind, "accepted")
                self.assertNotEqual((await self.turn("e a 21 gradi", session)).kind, "accepted")
        self.assertEqual(self.dispatched_temperatures(), [22, 22])

    async def test_abandoned_confirmation_stays_out_of_model_history(self):
        for i, cancel in enumerate((True, False)):
            with self.subTest(cancel=cancel):
                session = f"history-{i}"
                await self.set_study(session)
                question = await self.turn("a 21 gradi", session)
                self.assertEqual(question.kind, "clarify")
                if cancel:
                    await self.turn("no", session)
                await self.turn("come va il tempo", session)
                self.assertNotIn(question.text,
                                 [turn["assistant"] for turn in self.model_histories[-1]])
                self.assertNotEqual((await self.turn("sì", session)).kind, "accepted")
        self.assertEqual(self.dispatched_temperatures(), [22, 22])

    async def test_value_without_a_recent_same_session_target_never_offers_confirmation(self):
        await self.set_study()
        foreign = await self.turn("e a 21 gradi", "different-chat")
        self.assertEqual(foreign.kind, "reply")
        self.assertEqual(foreign.calls, [])
        self.assertEqual(len(self.model_inputs), 1)
        await self.turn("grazie")
        stale = await self.turn("e a 21 gradi")
        self.assertEqual(stale.kind, "reply")
        self.assertEqual(stale.calls, [])
        self.assertEqual(self.dispatched_temperatures(), [22])

    async def test_dry_run_revision_stays_in_dry_run(self):
        await self.set_study(dry_run=True)
        revised = await self.turn("e a 21 gradi", dry_run=True)
        self.assertEqual(revised.kind, "action", revised.issues)
        self.assertEqual(revised.calls[0].variables["temperatura"], 21)
        self.assertEqual((await self.turn("a 20 gradi", dry_run=True)).kind, "clarify")
        self.assertNotEqual((await self.turn("sì")).kind, "accepted")
        self.assertNotEqual((await self.turn("e a 20 gradi")).kind, "accepted")
        self.assertEqual(self.dispatched_temperatures(), [])

    async def test_read_only_plan_can_preview_a_dry_run_revision_without_consuming_it(self):
        await self.set_study(dry_run=True)
        proposal = await self.coordinator.plan("a", "a 21 gradi", "it")
        self.assertEqual(proposal.kind, "clarify")
        self.assertEqual((await self.turn("sì", dry_run=True)).kind, "reply")
        await self.set_study(dry_run=True)
        proposal = await self.coordinator.plan("a", "e a 21 gradi", "it")
        self.assertEqual(proposal.kind, "action", proposal.issues)
        result = await self.turn("e a 21 gradi", dry_run=True)
        self.assertEqual(result.calls[0].variables, {"stanza": "studio", "temperatura": 21})
        self.assertEqual(self.dispatched_temperatures(), [])

    async def test_configuration_replacement_expires_reference_and_confirmation(self):
        await self.set_study()
        self.state.tools = self.state.tools.copy()
        self.assertEqual((await self.turn("e a 21 gradi")).kind, "reply")
        await self.set_study()
        self.assertEqual((await self.turn("a 21 gradi")).kind, "clarify")
        self.state.configuration_revision += 1
        self.assertNotEqual((await self.turn("sì")).kind, "accepted")
        self.assertEqual(self.dispatched_temperatures(), [22, 22])

    async def test_confirmation_revalidates_exact_canonical_target(self):
        await self.set_study()
        self.assertEqual((await self.turn("a 21 gradi")).kind, "clarify")
        self.state.tools["temperature"].name_map["stanza"]["Studio"] = ["studio_hobby"]
        result = await self.turn("sì")
        self.assertNotEqual(result.kind, "accepted")
        self.assertEqual(self.dispatched_temperatures(), [22])

    async def test_service_error_discards_the_temperature_reference(self):
        await self.set_study()
        self.state.hass.call_service.side_effect = TimeoutError
        failed = await self.turn("e a 21 gradi")
        self.assertEqual(failed.kind, "error")
        self.state.hass.call_service.side_effect = None
        self.assertEqual((await self.turn("e a 20 gradi")).kind, "reply")
        self.assertEqual(self.dispatched_temperatures(), [22, 21])

    async def test_revised_value_must_pass_the_current_numeric_schema(self):
        await self.set_study()
        self.assertEqual((await self.turn("e a 37 gradi")).kind, "reply")
        self.assertEqual(len(self.model_inputs), 1)
        self.assertEqual(self.dispatched_temperatures(), [22])

    async def test_unsupported_and_negated_revisions_do_not_execute(self):
        for i, revision in enumerate(("e non a 21 gradi", "e a 21 gradi Fahrenheit",
                                      "e a 21 o 23 gradi", "e a 21%", "e a +21 gradi",
                                      "e a più 21 gradi", "e a meno 21 gradi",
                                      "e a -21 gradi")):
            with self.subTest(revision=revision):
                session = f"unsupported-{i}"
                await self.set_study(session)
                result = await self.turn(revision, session)
                self.assertNotIn(result.kind, ("action", "accepted"))
                self.assertNotEqual((await self.turn("sì", session)).kind, "accepted")
        self.assertEqual(self.dispatched_temperatures(), [22] * 8)

    async def test_existing_clarification_can_still_take_its_own_value_and_target(self):
        self.state.tools["lights"] = tool("lights", {"Sala": ["light.sala"]})
        question = await self.turn("Imposta la luminosità in Sala", "light")
        self.assertEqual(question.kind, "clarify")
        light = await self.turn("al 50%", "light")
        self.assertEqual(light.kind, "accepted", light.issues)
        self.assertEqual(light.calls[0].variables, {"target": "light.sala", "action": "on", "brightness": 50})
        question = await self.turn("Mettiamo a 21 gradi", "temperature")
        self.assertEqual(question.kind, "clarify")
        climate = await self.turn("21 gradi nello Studio", "temperature")
        self.assertEqual(climate.kind, "accepted", climate.issues)
        self.assertEqual(climate.calls[0].variables, {"stanza": "studio", "temperatura": 21})

    async def test_connected_value_does_not_replay_audio_for_an_unresolved_command(self):
        audio_inputs = []

        async def transcribe(profile, audio, fmt, language):
            audio_inputs.append(audio)
            return "imposta 21 gradi" if audio == b"first---" else "lo Studio"

        self.state.stt_runtime = SttRuntime(
            SttConfig(SttProfile(kind="wyoming"), SttProfile(kind="api")), provider=transcribe)
        for turn_id, audio, text in (("first", b"first---", "mettiamo a 21 gradi"),
                                     ("second", b"second--", "e a 21 gradi")):
            self.state.stt_runtime.vault.put(turn_id, turn_id, audio, AudioFormat(), "a")
            result = await self.coordinator.handle("a", text, "it", turn_id=turn_id,
                                                   audio_token=turn_id)
        self.assertEqual(result.kind, "reply")
        self.assertEqual(self.dispatched_temperatures(), [])
        self.assertEqual(audio_inputs, [])

import unittest
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import AsyncMock

from action_validation import clarification_slots, compatible_correction, qualified_clarification_target
from conversation import ConversationCoordinator
from hass_api import SatelliteInfo
from models import Area, Entity
from stt import AudioFormat, SttConfig, SttProfile, SttRuntime
from test_action_validation import climate_state
from test_phase7_planning import InlineExecutor


class TemperaturePlanningTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.state = climate_state()
        script = self.state.tools["temperature"]
        function = script.tool["function"]
        name = "test_assist_regola_temperatura"
        function["name"] = name
        function["parameters"]["properties"]["temperatura"] = {
            "type": "number", "minimum": 10, "maximum": 35, "multipleOf": 0.5,
        }
        self.state.tools = {name: replace(script, name=name)}
        self.state.provider_config = SimpleNamespace(tools=SimpleNamespace(kind="gemma"))
        self.state.hass = SimpleNamespace(call_service=AsyncMock())
        self.state.llama_executor = InlineExecutor()
        self.model_inputs = []

        def recognize(text, language, history):
            self.model_inputs.append(text)
            return [], ""

        self.state.recognizer = SimpleNamespace(get_tool_calls_with_history=recognize)
        self.coordinator = ConversationCoordinator(self.state)

    async def simulate(self, text, session="a"):
        return await self.coordinator.handle(session, text, "it", dry_run=True)

    def assert_temperature(self, plan, room, value):
        self.assertEqual(plan.kind, "action", plan.issues)
        self.assertEqual(plan.targets, (room,))
        self.assertEqual(len(plan.calls), 1)
        self.assertEqual(plan.calls[0].tool_id, "test_assist_regola_temperatura")
        self.assertEqual(plan.calls[0].variables, {"stanza": room, "temperatura": value})

    async def test_split_and_half_degrees_keep_the_spoken_value(self):
        for value, expected in (("venti due gradi", 22), ("22 gradi e mezzo", 22.5),
                                ("venti due gradi e mezzo", 22.5)):
            with self.subTest(value=value):
                self.assert_temperature(await self.simulate(f"Imposta lo studio a {value}"),
                                        "studio", expected)
        self.assert_temperature(await self.simulate("e a 21 gradi e mezzo"), "studio", 21.5)
        self.assertEqual((await self.simulate("a venti due gradi e mezzo")).kind, "clarify")
        self.assert_temperature(await self.simulate("Sì."), "studio", 22.5)
        self.assertFalse(self.model_inputs)

    async def test_half_degrees_survive_clarifying_the_action_or_the_room(self):
        for session, first, answer in (("action", "e ti lo studio a 22 gradi e mezzo", "Imposta 22 gradi e mezzo"),
                                       ("room", "Imposta 22 gradi e mezzo", "Lo studio")):
            with self.subTest(session=session):
                prompt = await self.simulate(first, session)
                self.assertEqual(prompt.kind, "clarify", prompt.issues)
                self.assertIn("22,5", prompt.text)
                self.assert_temperature(await self.simulate(answer, session), "studio", 22.5)

    async def test_invalid_half_and_relative_fragments_cannot_become_settings(self):
        for first in ("Imposta a 22,5 gradi e mezzo", "Imposta a 22 gradi e mezzo e mezzo",
                      "Imposta a 22 gradi e mezza", "Abbassa di 20 gradi", "Alza 20 gradi",
                      "Aumenta di 20 gradi", "Imposta la temperatura di 20 gradi",
                      "Più 20 gradi", "Imposta a +20 gradi", "Imposta a meno venti gradi"):
            with self.subTest(first=first):
                result = await self.simulate(first, first)
                self.assertFalse(result.calls)
                self.assertFalse((await self.simulate("Lo studio", first)).calls)
        self.state.hass.call_service.assert_not_awaited()

    def test_numeric_alias_is_not_a_room_when_spoken_as_temperature(self):
        tool = next(iter(self.state.tools.values()))
        tool.name_map["stanza"]["Venti Due"] = ["studio"]
        self.assertTrue(qualified_clarification_target(self.state, "Venti Due"))
        self.assertFalse(qualified_clarification_target(self.state, "venti due gradi"))
        self.assertIsNone(clarification_slots(self.state, "Imposta venti due gradi"))
        self.assertFalse(compatible_correction(self.state, "Imposta venti due gradi", "Lo studio"))

    def test_adjacent_extra_number_keeps_a_setpoint_ambiguous(self):
        for text in ("Imposta uno venti due gradi", "Imposta 22 gradi e uno", "Imposta 22 gradi,uno"):
            with self.subTest(text=text):
                self.assertIsNone(clarification_slots(self.state, text))

    async def test_missing_verb_then_repeated_room_then_explicit_degrees(self):
        for phrase in ("e ti lo studio a 22 gradi", "Lo studio."):
            question = await self.simulate(phrase)
            self.assertEqual(question.kind, "clarify")
            self.assertFalse(question.calls)
            self.assertIn("studio", question.text.casefold())
            self.assertIn("22", question.text)
        self.assert_temperature(await self.simulate("Imposta 22 gradi."), "studio", 22)
        self.assert_temperature(await self.simulate("e a 21 gradi"), "studio", 21)
        self.assertFalse(self.model_inputs)
        self.state.hass.call_service.assert_not_called()

    async def test_missing_verb_requires_confirmation_once_even_with_audio(self):
        runtime = SttRuntime(SttConfig(SttProfile(kind="wyoming"), SttProfile(kind="api")))
        self.state.stt_runtime = runtime
        runtime.correct = AsyncMock(side_effect=AssertionError("confirmation is local"))
        for key, phrase in (("t1", "E ti lo studio Hobby a ventidue gradi."), ("t2", "Sì.")):
            runtime.vault.put(key, key, b"abcd", AudioFormat(), "a")
            result = await self.coordinator.handle("a", phrase, "it", audio_token=key, turn_id=key)
            if key == "t1":
                self.assertEqual(result.kind, "clarify")
                self.assertIn("studio hobby", result.text.casefold())
                self.assertFalse(result.calls)
                self.state.hass.call_service.assert_not_called()
        self.assertEqual(result.kind, "accepted")
        self.assertEqual(result.calls[0].variables, {"stanza": "studio_hobby", "temperatura": 22})
        self.assertFalse((await self.coordinator.handle("a", "Sì", "it")).calls)
        self.state.hass.call_service.assert_awaited_once()
        self.assertFalse(runtime.vault.records)

    async def test_cancelled_prompt_cannot_leak_into_a_new_temperature_request(self):
        await self.simulate("E ti lo studio Hobby a 20 gradi")
        self.assertEqual((await self.simulate("Annulla")).kind, "cancelled")
        self.assertFalse((await self.simulate("Sì.")).calls)
        fresh = await self.simulate("E ti lo studio a 22 gradi")
        self.assertEqual(fresh.kind, "clarify")
        self.assertFalse(fresh.calls)
        self.assert_temperature(await self.simulate("Sì."), "studio", 22)

    async def test_neither_order_of_room_and_degrees_can_cross_mode_or_satellite(self):
        for first, last in (("Imposta 22 gradi", "Lo studio."), ("Lo studio.", "Imposta 22 gradi"),
                            ("E ti lo studio a 22 gradi", "Sì.")):
            with self.subTest(first=first):
                await self.simulate(first, first)
                answer = await self.coordinator.handle(first, last, "it")
                self.assertFalse(answer.calls)
                chat = "mic-" + first
                await self.coordinator.handle(chat, first, "it", satellite=SatelliteInfo(area_id="studio"))
                answer = await self.coordinator.handle(chat, last, "it", satellite=SatelliteInfo(area_id="studio_hobby"))
                self.assertFalse(answer.calls)
        self.state.hass.call_service.assert_not_called()

    async def test_bare_room_reminder_and_preview_do_not_consume_consent(self):
        await self.simulate("E ti lo studio a 22 gradi")
        repeated = await self.simulate("Studio.")
        self.assertEqual(repeated.kind, "clarify")
        self.assertFalse(repeated.calls)
        preview = await self.coordinator.plan("a", "Sì.", "it")
        self.assert_temperature(preview, "studio", 22)
        self.assert_temperature(await self.simulate("Imposta 22 gradi."), "studio", 22)
        self.assertFalse((await self.simulate("Sì.")).calls)

    async def test_room_first_needs_an_explicit_action_and_is_single_use(self):
        question = await self.simulate("Lo studio.")
        self.assertEqual(question.kind, "clarify")
        self.assertFalse(question.calls)
        self.assert_temperature(await self.simulate("Imposta 22 gradi."), "studio", 22)
        self.assertFalse((await self.simulate("Imposta 21 gradi.")).calls)
        await self.simulate("Lo studio.", "no-action")
        self.assertFalse((await self.simulate("Sì", "no-action")).calls)
        await self.simulate("Lo studio.", "other")
        self.assertFalse((await self.simulate("Imposta 22 gradi", "new")).calls)

    async def test_temperature_suggestion_expires_on_conflict_topic_or_configuration_change(self):
        first = "E ti lo studio a 22 gradi"
        for text in ("Annulla", "No", "Lo studio Hobby", "Imposta 25 gradi", "Imposta 22 gradi?",
                     "Non impostare 22 gradi", "Imposta 22 per cento", "Imposta 22 gradi e spegni tutto",
                     "Grazie", "Imposta 22 gradi Fahrenheit"):
            with self.subTest(text=text):
                await self.simulate(first, text)
                self.assertFalse((await self.simulate(text, text)).calls)
                self.assertFalse((await self.simulate("Sì", text)).calls)
        await self.simulate(first)
        self.state.configuration_revision += 1
        self.assertFalse((await self.simulate("Sì")).calls)
        await self.simulate(first, "dry")
        self.assertFalse((await self.coordinator.handle("dry", "Sì", "it")).calls)
        self.state.hass.call_service.assert_not_called()

    async def test_no_confirmation_for_inexact_unsafe_or_ambiguous_fragments(self):
        for text in ("E ti lo studio Obby a 22 gradi", "Non lo studio a 22 gradi",
                     "E ti lo studio a 22 gradi?", "Lo studio a 36 gradi",
                     "E ti lo studio e studio Hobby a 22 gradi", "Lo studio a 22 o 23 gradi",
                     "E ti lo studio a 22 gradi Fahrenheit"):
            self.assertFalse((await self.simulate(text, text)).calls)
            self.assertFalse((await self.simulate("Sì", text)).calls)
        self.state.hass_info.catalog_entities["climate.hidden"] = Entity("climate.hidden", "Studio")
        await self.simulate("E ti lo studio a 22 gradi")
        self.assertFalse((await self.simulate("Sì")).calls)

    async def test_valid_elided_article_and_stale_selector(self):
        script = next(iter(self.state.tools.values()))
        script.name_map["stanza"]["Ufficio"] = ["studio"]
        for apostrophe in ("’", "'"):
            text = f"Imposta la temperatura dell{apostrophe}ufficio a 22 gradi"
            self.assert_temperature(await self.simulate(text, apostrophe), "studio", 22)
        self.assertEqual(self.model_inputs, [])
        script.field_targets["stanza"] = ["studio_hobby"]
        command = "Metti lo studio a 22 gradi"
        self.assertNotEqual((await self.simulate(command)).kind, "action")
        self.assertEqual(self.model_inputs, [command])

    async def test_complete_commands_resolve_exact_room_without_gemma(self):
        for command, room, value in (
            ("Metti lo studio a 22 gradi", "studio", 22),
            ("Imposta la temperatura dello Studio Hobby a 22,5 °C.", "studio_hobby", 22.5),
        ):
            with self.subTest(command=command):
                self.assert_temperature(await self.simulate(command, room), room, value)
        self.assertEqual(self.model_inputs, [])

    async def test_complete_temperature_commands_resolve_italian_room_synonyms(self):
        script = next(iter(self.state.tools.values()))
        for label, target in (("Soggiorno", "soggiorno"), ("Camera da letto", "camera_da_letto")):
            self.state.hass_info.areas[target] = Area(target, label)
            script.name_map["stanza"][label] = [target]

        self.assert_temperature(await self.simulate("Metti il salone a 21,5 gradi"), "soggiorno", 21.5)
        self.assert_temperature(await self.simulate("Imposta la temperatura della camera a ventidue gradi"),
                                "camera_da_letto", 22)
        self.assert_temperature(await self.simulate("Imposta la temperatura in camera a 20,5 gradi"),
                                "camera_da_letto", 20.5)
        for label, target in (("Salone", "soggiorno"), ("La camera", "camera_da_letto")):
            self.assertEqual((await self.simulate("Imposta 22 gradi", label)).kind, "clarify")
            self.assert_temperature(await self.simulate(label, label), target, 22)
        prompt = await self.simulate("La camera a 20 gradi", "fragment")
        self.assertEqual(prompt.kind, "clarify")
        self.assertFalse(prompt.calls)
        self.assert_temperature(await self.simulate("Sì", "fragment"), "camera_da_letto", 20)
        prompt = await self.simulate("Il salone", "room-first")
        self.assertEqual(prompt.kind, "clarify")
        self.assertFalse(prompt.calls)
        self.assert_temperature(await self.simulate("Imposta 22 gradi", "room-first"), "soggiorno", 22)
        self.assertEqual(self.model_inputs, [])

    async def test_temperature_shortcut_requires_an_uncontested_offered_area(self):
        script = next(iter(self.state.tools.values()))
        self.state.hass_info.areas["camera_da_letto"] = Area("camera_da_letto", "Camera da letto")
        script.name_map["stanza"]["Camera da letto"] = ["camera_da_letto"]
        inventory = self.state.hass_info.catalog_entities
        command = "Imposta la temperatura della camera a 22 gradi"
        for label in ("Camera", "Della camera", "Camera da letto"):
            with self.subTest(label=label):
                inventory["sensor.other"] = Entity("sensor.other", label)
                self.assertFalse((await self.simulate(command, label)).calls)
        del inventory["sensor.other"]
        script.field_targets["stanza"] = ["studio"]
        self.assertFalse((await self.simulate(command, "unoffered")).calls)
        self.state.hass.call_service.assert_not_called()

    async def test_clarification_and_value_revision_use_same_room_without_gemma(self):
        first = await self.simulate("Mettiamo 22 gradi")
        self.assertEqual(first.kind, "clarify")
        self.assertIn("missing-target", first.issues)
        self.assertNotEqual((await self.simulate("Lo studio", "other")).kind, "action")
        self.model_inputs.clear()

        self.assert_temperature(await self.simulate("Lo studio"), "studio", 22)
        self.assert_temperature(await self.simulate("e a 21 gradi"), "studio", 21)
        self.assertEqual(self.model_inputs, [])
        self.state.hass.call_service.assert_not_called()

    async def test_accented_temperature_fragment_requires_explicit_confirmation(self):
        self.assert_temperature(await self.simulate("Metti lo studio a 22 gradi"), "studio", 22)
        reply = await self.simulate("È a 21 gradi.")
        self.assertEqual(reply.kind, "clarify")
        self.assertIn("confirm-value-revision", reply.issues)
        self.assertFalse(reply.calls)
        self.assert_temperature(await self.simulate("Sì"), "studio", 21)
        self.assertFalse((await self.simulate("È a 21 gradi?", "other")).calls)
        self.state.hass.call_service.assert_not_called()

    async def test_room_choice_keeps_degrees_and_respects_the_catalog(self):
        command = "Metti lo studio Obby a 21 gradi."
        first = await self.simulate(command)
        self.assertEqual(first.source, "area-choice")
        self.assertFalse(first.calls)
        self.assert_temperature(await self.simulate("La seconda"), "studio_hobby", 21)
        self.assert_temperature(await self.simulate("e a 22 gradi"), "studio_hobby", 22)
        self.assertEqual(self.model_inputs, [])
        script = next(iter(self.state.tools.values()))
        script.name_map["stanza"]["Studio Obby"] = ["studio_hobby"]
        self.assert_temperature(await self.simulate(command), "studio_hobby", 21)
        del script.name_map["stanza"]["Studio Obby"]
        script.field_targets["stanza"] = ["studio"]
        self.assertNotEqual((await self.simulate(command)).source, "area-choice")

    async def test_two_turn_question_keeps_the_temperature_with_or_without_audio(self):
        primary = SttProfile(kind="wyoming")
        runtime = SttRuntime(SttConfig(primary, SttProfile(kind="api")))
        self.state.stt_runtime = runtime
        runtime.correct = AsyncMock(return_value=(["Mettiamo 22 gradi", "Lo studio"], [100, 110]))
        for chat in ("text", "phone"):
            for key, text in (("t1", "Mettiamo 22 gradi"), ("t2", "Lo studio Obby.")):
                token = None
                if chat == "phone":
                    token = key
                    runtime.vault.put(key, token, b"abcd", AudioFormat(), chat)
                plan = await self.coordinator.handle(chat, text, "it", audio_token=token, turn_id=key, dry_run=True)
                self.assertEqual(plan.kind, "clarify")
                self.assertFalse(plan.calls)
            self.assertEqual(plan.source, "area-choice")
            self.assert_temperature(await self.simulate("La seconda stanza.", chat), "studio_hobby", 22)
        runtime.correct.assert_awaited_once()
        self.assertFalse(runtime.vault.records)
        self.assertEqual(self.model_inputs, [])

    async def test_conflicting_corrected_temperature_abandons_room_choice(self):
        primary = SttProfile(kind="wyoming")
        runtime = SttRuntime(SttConfig(primary, SttProfile(kind="api")))
        self.state.stt_runtime = runtime
        runtime.correct = AsyncMock(return_value=(["Mettiamo 19 gradi", "Lo studio"], [100, 110]))
        for key, text in (("t1", "Mettiamo 22 gradi"), ("t2", "Studio Obby")):
            runtime.vault.put(key, key, b"abcd", AudioFormat(), "a")
            plan = await self.coordinator.handle("a", text, "it", audio_token=key, turn_id=key, dry_run=True)
        self.assertIn("clarification-conflict", plan.issues)
        self.assertFalse((await self.simulate("La seconda stanza")).targets)
        self.assertFalse(runtime.vault.records)

    async def test_cloud_cannot_silently_pick_a_room_or_remove_a_qualifier(self):
        primary = SttProfile(kind="wyoming")
        runtime = SttRuntime(SttConfig(primary, SttProfile(kind="api")))
        self.state.stt_runtime = runtime
        command = "Metti lo studio Obby a 21 gradi"
        runtime.correct = AsyncMock(return_value=([command, "Lo studio"], [100, 110]))
        for key, text in (("t1", command), ("t2", "Studio Obby")):
            runtime.vault.put(key, key, b"abcd", AudioFormat(), "a")
            result = await self.coordinator.handle("a", text, "it", audio_token=key, turn_id=key, dry_run=True)
            self.assertEqual(result.kind, "clarify")
            self.assertFalse(result.calls)
        runtime.correct.assert_awaited_once()
        self.assert_temperature(await self.simulate("La seconda"), "studio_hobby", 21)
        self.assertFalse(runtime.vault.records)

    async def test_qualified_temperature_with_only_value_missing(self):
        self.assertEqual((await self.simulate("Imposta la temperatura dello studio")).kind, "clarify")
        self.model_inputs.clear()
        self.assert_temperature(await self.simulate("a 22 gradi"), "studio", 22)
        self.assertEqual(self.model_inputs, [])

    async def test_schemas_still_validate_range_and_step(self):
        for value in ("36", "22,2"):
            with self.subTest(value=value):
                plan = await self.simulate(f"Metti lo studio a {value} gradi", value)
                self.assertEqual(plan.kind, "clarify")
                self.assertIn("unresolved:temperatura", plan.issues)
        self.assertEqual(self.model_inputs, [])

    async def test_collision_and_multiple_routes_stay_with_existing_recognizer(self):
        command = "Metti lo studio a 22 gradi"
        hidden = Entity("climate.hidden", "Studio")
        self.state.hass_info.catalog_entities[hidden.entity_id] = hidden
        self.assertNotEqual((await self.simulate(command, "collision")).kind, "action")
        del self.state.hass_info.catalog_entities[hidden.entity_id]
        other = replace(next(iter(self.state.tools.values())), name="other")
        self.state.tools["other"] = other
        self.assertNotEqual((await self.simulate(command, "routes")).kind, "action")
        self.assertEqual(self.model_inputs, [command, command])

    async def test_authorized_mapping_is_required_even_for_registry_rooms(self):
        self.state.tools["test_assist_regola_temperatura"].name_map["stanza"].pop("Studio")
        command = "Metti lo studio a 22 gradi"
        self.assertNotEqual((await self.simulate(command)).kind, "action")
        self.assertEqual(self.model_inputs, [command])

    async def test_unsupported_phrasings_do_not_trigger_fast_action(self):
        for text in (
            "Metti lo Studio Hobb a 22 gradi",
            "Metti lo studio e studio Hobby a 22 gradi",
            "Metti lo studio a 22 gradi Fahrenheit",
            "Metti lo studio a 22 o 23 gradi",
            "Se esci metti lo studio a 22 gradi",
            "Metti lo studio a 22 gradi?",
            "Mettilo a 22 gradi",
            "Imposta 22 gradi lo studio",
        ):
            with self.subTest(text=text):
                self.assertNotEqual((await self.simulate(text, text)).kind, "action")
        self.state.hass.call_service.assert_not_called()

    async def test_api_profile_keeps_its_recognizer(self):
        self.state.provider_config.tools.kind = "api"
        command = "Metti lo studio a 22 gradi"
        self.assertNotEqual((await self.simulate(command)).kind, "action")
        self.assertEqual(self.model_inputs, [command])

    async def test_absent_provider_profile_keeps_existing_recognizer(self):
        del self.state.provider_config
        command = "Metti lo studio a 22 gradi"
        self.assertNotEqual((await self.simulate(command)).kind, "action")
        self.assertEqual(self.model_inputs, [command])

    async def test_audio_correction_still_checks_and_uses_both_transcripts(self):
        audio = []

        async def transcribe(profile, data, fmt, language):
            audio.append(data)
            return "imposta 22 gradi" if data == b"first-" else "lo studio"

        self.state.stt_runtime = SttRuntime(
            SttConfig(SttProfile(kind="wyoming"), SttProfile(kind="api")),
            provider=transcribe,
        )

        async def turn(turn_id, text, data):
            token = f"token-{turn_id}"
            self.state.stt_runtime.vault.put(turn_id, token, data, AudioFormat(), "a")
            return await self.coordinator.handle(
                "a", text, "it", turn_id=turn_id, audio_token=token, dry_run=True)

        self.assertEqual((await turn("first", "Mettiamo 22 gradi", b"first-")).kind, "clarify")
        corrected = await turn("second", "Imposta 22 gradi", b"second")
        self.assert_temperature(corrected, "studio", 22)
        self.assertEqual(audio, [b"first-", b"second"])
        self.assertEqual(corrected.stt["corrected"], ["imposta 22 gradi", "lo studio"])
        self.assertEqual(self.model_inputs, [])
        self.state.hass.call_service.assert_not_called()

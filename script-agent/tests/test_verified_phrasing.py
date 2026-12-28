"""Natural phrasing must select the same verified target as a direct request."""
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock
from conversation import ConversationCoordinator
from action_validation import index_assist
from models import Entity
from room_heating import CONTROL, SETPOINT
from test_room_heating import heating
from test_studio_combo import fixture
from test_named_devices import DESK, CORRIDOR, FAN_ID, KITCHEN, LIGHTS, SALONE, VERANDA
from test_light_levels import HOBBY


def catalog():
    state = fixture()
    state.tools.update(heating().tools)
    state.provider_config = SimpleNamespace(tools=SimpleNamespace(kind="chatgpt"))
    state.recognizer.get_tool_calls_with_history.return_value = ([], "")
    state.hass.check_services = AsyncMock()
    for area, names in {"studio": ["study"], "studio_hobby": ["second study", "secondo studio"],
                        "cucina": ["kitchen"], "soggiorno": ["living room"],
                        "camera_da_letto": ["bedroom"], "bagno": ["bathroom"],
                        "corridoio": ["hallway"]}.items():
        state.overrides.names.by_kind["area"][area] = [state.hass_info.areas[area].name, *names]
        if area != "cucina":
            key = "climate." + area
            state.hass_info.entities[key] = Entity(key, "Radiator " + area, area_id=area)
            for tool in (CONTROL, SETPOINT):
                for name in names:
                    state.tools[tool].name_map["stanza"][name] = [area]
    state.set_home_info(state.hass_info)
    state.auto_scripts = True
    index_assist(state)
    return state


class VerifiedPhrasing(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.state = catalog()
        self.agent = ConversationCoordinator(self.state)

    async def say(self, text, lang):
        return await self.agent.handle(text, text, lang, dry_run=True)

    async def test_courteous_requests_and_device_word_order(self):
        for lang, text, target, action in (
                ("it", "Mi accendi la luce in camera da letto?", "light.camera_principale", "on"),
                ("it", "Puoi spegnere la luce in cucina?", KITCHEN, "off"),
                ("it", "Per favore, accendi la luce in salone.", SALONE, "on"),
                ("it", "Togli la luce in bagno, per favore.", "light.bagno_principale", "off"),
                ("it", "Fammi luce in veranda.", VERANDA, "on"),
                ("it", "Puoi spegnere la ventola del bagno?", FAN_ID, "off"),
                ("it", "Accendi l’aspiratore del bagno.", FAN_ID, "on"),
                ("en", "Could you switch off the light in the bedroom?", "light.camera_principale", "off"),
                ("en", "Please turn the living room light on.", SALONE, "on"),
                ("en", "Turn the veranda light off.", VERANDA, "off"),
                ("en", "Kitchen light off, thanks.", KITCHEN, "off"),
                ("en", "Can you turn on the bathroom extractor fan?", FAN_ID, "on"),
                ("en", "Turn off the study radiator.", "studio", "off"),
                ("en", "Switch the heating off in the study.", "studio", "off"),
                ("en", "Could you turn the bathroom heating on?", "bagno", "on"),
                ("it", "Spegni la luce del secondo studio.", HOBBY, "off"),
                ("en", "Switch off the light in the second study.", HOBBY, "off")):
            with self.subTest(text=text):
                p = await self.say(text, lang)
                self.assertEqual((p.kind, p.targets), ("action", (target,)), p.issues)
                self.assertEqual(p.calls[0].variables["action"], action)

    async def test_explicit_settings(self):
        for lang, text, target, values in (
                ("it", "Luce dello studio al massimo, per favore.", DESK, {"luminosita": 100}),
                ("en", "Study light magenta at 20%.", DESK, {"luminosita": 20, "tonalita": 300}),
                ("en", "Set the hallway light to one percent.", CORRIDOR, {"luminosita": 1}),
                ("en", "Set the study light to full brightness, please.", DESK, {"luminosita": 100}),
                ("it", "Porta il termostato del salone a 21 gradi e mezzo.", "soggiorno", {"temperatura": 21.5}),
                ("en", "Set the living room thermostat to 21 and a half degrees.", "soggiorno", {"temperatura": 21.5})):
            with self.subTest(text=text):
                p = await self.say(text, lang)
                self.assertEqual((p.kind, p.targets), ("action", (target,)), p.issues)
                self.assertTrue(values.items() <= p.calls[0].variables.items())

    async def test_english_missing_target_stays_in_english(self):
        result = await self.say("Please turn on the light.", "en")
        self.assertEqual(result.kind, "clarify")
        self.assertIn("Which", result.text)

    async def test_invalid_english_model_proposals_stay_in_english(self):
        for text, tool, args, expected in (
                ("Set the veranda light to blue.", LIGHTS,
                 {"target": "veranda", "action": "blue"}, "Which"),
                ("Set the kitchen heating to 19 degrees.", SETPOINT,
                 {"stanza": "kitchen", "temperatura": 19}, "Could")):
            with self.subTest(text=text):
                self.state.recognizer.get_tool_calls_with_history.return_value = ([(tool, args)], "")
                result = await self.agent.handle(text, text, "en")
                self.assertEqual(result.kind, "clarify")
                self.assertTrue(result.text.startswith(expected), result.text)
                self.state.hass.call_service.assert_not_called()

    async def test_compounds_require_every_clause(self):
        for lang, text, targets in (
                ("en", "Turn off the living room and kitchen lights.", (SALONE, KITCHEN)),
                ("en", "Set the light to white and turn on the heating in the study.", (DESK, "studio")),
                ("it", "In bagno spegni prima la luce e poi accendi l'aspiratore.", ("light.bagno_principale", FAN_ID)),
                ("en", "Set the second study thermostat to 22 degrees, then turn off the heating in the study.",
                 ("studio_hobby", "studio"))):
            with self.subTest(text=text):
                p = await self.say(text, lang)
                self.assertEqual((p.kind, p.targets), ("action", targets), p.issues)

    async def test_questions_negation_and_unresolved_clauses_do_not_dispatch(self):
        for lang, text in (
                ("it", "Accendi il salone?"), ("it", "Forse accendi in cucina, per favore."),
                ("it", "Puoi non accendere la luce in camera?"), ("it", "Puoi spegnere lo studio se esco?"),
                ("it", "Spegni la luce del secondo studio o della cucina"),
                ("it", "Spegni la luce in bagno e accendi l'aspiratore in cucina"),
                ("en", "Turn off the study?"), ("en", "Could you not turn on the bathroom fan?"),
                ("en", "Could you turn off the kitchen light if I leave?"),
                ("en", "Please turn off the bedroom light or the study light."),
                ("en", "Turn the kitchen light off, then turn on the unknown light."),
                ("en", "Turn off the study and don't turn on the hallway light."),
                ("en", "Turn off the second study and the study or bathroom."),
                ("en", "Set the kitchen light to warm white at 70 percent.")):
            with self.subTest(text=text):
                p = await self.agent.handle(text, text, lang)
                self.assertNotIn(p.kind, ("action", "accepted"))
                self.state.hass.call_service.assert_not_called()

    async def test_full_label_collision_must_not_select_a_room(self):
        info = self.state.hass_info
        info.entities["switch.other"] = Entity("switch.other", "Second study", area_id="cucina")
        self.state.set_home_info(info)
        index_assist(self.state)
        self.assertNotEqual((await self.say("Turn off the second study light.", "en")).kind, "action")

class ReadAfterAction(unittest.IsolatedAsyncioTestCase):
    async def test_approval_for_one_action_does_not_authorize_an_extra_read(self):
        from test_inventory_commands import InventoryTests
        example = InventoryTests()
        example.setUp()
        name = "sensor.termometro_salone_temperature"
        example.info.entities[name] = Entity(name, "Sala", area_id="soggiorno")
        example.add(name, "21", unit_of_measurement="°C", device_class="temperature")
        text = "Prima spegni la luce del salone, poi dimmi che temperatura c'è lì."
        plan = await example.say(text, expected_action=[])
        self.assertIn("approved-action-changed", plan.issues)
        example.hass._registry_command.assert_not_called()
        example.hass.call_service.assert_not_called()

    async def test_report_reads_after_accepted_write_and_preserves_simulation(self):
        from test_inventory_commands import InventoryTests
        example = InventoryTests()
        example.setUp()
        name = "sensor.termometro_salone_temperature"
        example.info.entities[name] = Entity(name, "Sala", area_id="soggiorno")
        example.add(name, "21", unit_of_measurement="°C", device_class="temperature")
        text = "Prima spegni la luce del salone, poi dimmi che temperatura c'è lì."
        preview = await example.say(text, session="test", dry_run=True)
        self.assertEqual(preview.kind, "action")
        self.assertNotIn("21", preview.text)
        example.hass.call_service.assert_not_called()
        async def change(*args, **kwargs):
            await example.apply(*args, **kwargs)
            example.states[name]["state"] = "23"
        example.hass.call_service.side_effect = change
        example.states[SALONE]["state"] = "on"
        reply = await example.say(text, session="live")
        self.assertEqual(reply.kind, "accepted")
        self.assertEqual(example.states[SALONE]["state"], "off")
        self.assertIn("23", reply.text)
        self.assertNotIn("21", reply.text)

    async def test_unavailable_sensor_rejects_entire_batch(self):
        from test_inventory_commands import InventoryTests
        example = InventoryTests()
        example.setUp()
        reply = await example.say("Spegni la luce del salone, poi dimmi che temperatura c'è lì.")
        self.assertEqual(reply.kind, "clarify")
        example.hass.call_service.assert_not_called()

class BindingGuards(unittest.IsolatedAsyncioTestCase):
    async def test_no_lost_qualifiers_during_normalization(self):
        for label, text, lang in (
                ("Aspiratore del bagno", "Accendi l’aspiratore del bagno.", "it"),
                ("Study heating", "Set the study heating to 22 degrees.", "en"),
                ("Second study lights", "Turn off the study and second study lights.", "en"),
                ("Bathroom extractor fan", "Turn the bathroom extractor fan on.", "en")):
            with self.subTest(label=label):
                state = catalog()
                info = state.hass_info
                info.catalog_entities["switch.duplicate"] = Entity("switch.duplicate", label, area_id="cucina")
                state.set_home_info(info)
                index_assist(state)
                plan = await ConversationCoordinator(state).handle("test", text, lang)
                self.assertNotIn(plan.kind, ("action", "accepted"))
                state.hass.call_service.assert_not_called()

    async def test_status_question_after_heating_is_not_a_room_list(self):
        state = catalog()
        agent = ConversationCoordinator(state)
        for text, lang in (
                ("Accendi il riscaldamento in camera, poi dimmi in quali stanze è acceso.", "it"),
                ("Turn on the heating in the bedroom, then tell me which rooms have the heating on.", "en")):
            with self.subTest(text=text):
                plan = await agent.handle(text, text, lang, dry_run=True)
                self.assertEqual((plan.kind, plan.targets), ("action", ("camera_da_letto",)))
                self.assertIn("status" if lang == "en" else "stato", plan.text)
                state.hass.call_service.assert_not_called()

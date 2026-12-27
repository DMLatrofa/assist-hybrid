import unittest
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import AsyncMock

from action_validation import validate_proposals
from conversation import ConversationCoordinator
from fast_intents import LightFastPath
from hass_api import HomeAssistantInfo, Tool
from models import Area, Entity
from stt import AudioFormat, SttConfig, SttProfile, SttRuntime
from test_action_validation import tool
from test_phase7_planning import InlineExecutor
from tool_mapping import HomeGeometry


def area_setup():
    areas = {
        "studio": Area("studio", "Studio"),
        "studio_hobby": Area("studio_hobby", "Studio Hobby"),
        "corridoio": Area("corridoio", "Corridoio"),
    }
    script = Tool(
        name="regola_luminosita",
        tool={"type": "function", "function": {"name": "regola_luminosita", "parameters": {
            "type": "object",
            "properties": {
                "stanza": {"type": "string", "enum": ["Corridoio", "Studio", "Studio Hobby"]},
                "luminosita": {"type": "number", "minimum": 0, "maximum": 100},
            },
            "required": ["stanza"],
        }}},
        name_map={"stanza": {area.name: [area.area_id] for area in areas.values()}},
        field_kinds={"stanza": "area"},
        field_targets={"stanza": list(areas)},
        field_units={"luminosita": "percent"},
        capability_domains={"light"},
        intent_actions={"on": {"luminosita": 100}, "off": {"luminosita": 0}, "set": {}},
    )
    info = HomeAssistantInfo(states={}, entities={}, areas=areas, floors={})
    return SimpleNamespace(hass_info=info, geometry=HomeGeometry.from_info(info),
                           tools={script.name: script}), script


class AreaClarificationTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.state, _ = area_setup()
        self.model = []
        def recognize(text, _language):
            self.model.append(text)
            return [], ""
        self.state.recognizer = SimpleNamespace(get_tool_calls=recognize)
        self.state.llama_executor = InlineExecutor()
        self.state.provider_config = SimpleNamespace(tools=SimpleNamespace(kind="gemma"))
        self.coord = ConversationCoordinator(self.state)

    async def simulate(self, text, session="a"):
        return await self.coord.handle(session, text, "it", dry_run=True)

    async def test_percentage_after_long_chat_uses_explicit_room_without_model(self):
        for _ in range(11):
            await self.simulate("Accendi la luce in studio Hobby")
        for text, room, value in (
            ("Imposta la luminosità dello studio al 30%", "studio", 30),
            ("Regola la luminosità del corridoio al 55 per cento.", "corridoio", 55),
            ("Metti la luminosità in studio Hobby al 70 %", "studio_hobby", 70),
        ):
            result = await self.simulate(text)
            self.assertEqual(result.kind, "action", result.issues)
            self.assertEqual(result.calls[0].variables, {"stanza": room, "luminosita": value})
            recap = await self.simulate("Qual è il mio ultimo comando?")
            self.assertIn(f"{value}%", recap.text)
        self.assertEqual(self.model, [])

    async def test_missing_h_is_a_choice_not_an_alias(self):
        for answer, target in (("La prima", "studio"), ("La seconda.", "studio_hobby"),
                               ("La prima stanza.", "studio"), ("La seconda stanza", "studio_hobby")):
            question = await self.simulate("Spegni la luce in studio, Obby.", answer)
            self.assertEqual(question.kind, "clarify")
            self.assertFalse(question.calls)
            self.assertIn("Studio Hobby", question.text)
            result = await self.simulate(answer, answer)
            self.assertEqual(result.targets, (target,))
            self.assertEqual(result.calls[0].variables, {"stanza": target, "luminosita": 0})
        self.assertEqual(self.model, [])
        self.assertEqual((await self.simulate("Accendi la luce in studio")).targets, ("studio",))

    async def test_room_choices_expire_and_do_not_accept_generic_confirmations(self):
        command = "Accendi la luce in studio Obby"
        for answer in ("Sì", "Studio", "Lo studio", "Studio Hobby", "Studio Obby",
                       "Sì, la seconda", "La prima?", "No", "Annulla"):
            await self.simulate(command, answer)
            self.assertFalse((await self.simulate(answer, answer)).targets)
        await self.simulate(command)
        self.assertFalse((await self.simulate("la seconda", "other")).targets)
        self.state.configuration_revision += 1
        self.assertFalse((await self.simulate("la seconda")).targets)
        await self.simulate(command)
        live = await self.coord.handle("a", "la seconda", "it")
        self.assertFalse(live.targets)
        await self.simulate(command)
        await self.simulate("Annulla")
        self.assertFalse((await self.simulate("la prima")).targets)

    async def test_unresolved_name_in_a_full_command_and_short_answer_still_checks_the_verb(self):
        runtime = self.state.stt_runtime = SttRuntime(
            SttConfig(SttProfile(kind="wyoming"), SttProfile(kind="api")))
        runtime.correct = AsyncMock(return_value=(["Spegni la luce in studio Obby", "Studio"], [100, 110]))
        for key, text in (("t1", "Accendi la luce in studio Obby"), ("t2", "Studio Obby")):
            runtime.vault.put(key, key, b"abcd", AudioFormat(), "a")
            plan = await self.coord.handle("a", text, "it", audio_token=key, turn_id=key, dry_run=True)
            self.assertFalse(plan.calls)
        runtime.correct.assert_awaited_once()
        self.assertIn("clarification-conflict", plan.issues)
        self.assertFalse((await self.simulate("La seconda")).calls)
        self.assertFalse(runtime.vault.records)

    async def test_no_room_suggestion_for_negated_or_compound_request(self):
        for command in ("Non accendere la luce in studio Obby", "Accendi la luce in studio Obby?",
                        "Accendi la luce in studio Obby e spegni in studio", "Accendi la luce in studio Nor"):
            result = await self.simulate(command, command)
            self.assertFalse(result.targets)
            self.assertNotEqual(result.source, "area-choice")

    async def test_misheard_light_is_a_question_until_an_explicit_answer(self):
        for verb, level in (("Accendi", 100), ("Spegni", 0)):
            first = await self.simulate(f"{verb} alluce di studio.", verb)
            self.assertEqual((first.kind, first.calls), ("clarify", []))
            self.assertIn("la luce in studio", first.text.lower())
            answer = await self.simulate("La luce in studio.", verb)
            self.assertEqual(answer.kind, "action", answer.issues)
            self.assertEqual(answer.calls[0].variables, {"stanza": "studio", "luminosita": level})
        self.assertFalse(self.model)

    async def test_no_guess_for_close_room_cancellation_yes_or_new_chat(self):
        for reply in ("La luce in studio Hobby", "Sì", "Annulla", "Lo studio", "No"):
            await self.simulate("Accendi alluce di studio", reply)
            self.assertNotEqual((await self.simulate(reply, reply)).kind, "action")
        self.assertNotEqual((await self.simulate("La luce in studio", "new")).kind, "action")
        await self.simulate("Accendi alluce di studio")
        self.state.configuration_revision += 1
        self.assertNotEqual((await self.simulate("La luce in studio")).kind, "action")

    async def test_yes_requires_an_explicit_light_and_changed_room_stops(self):
        await self.simulate("Accendi alluce di studio")
        prompt = await self.simulate("Sì")
        self.assertEqual(prompt.kind, "clarify")
        self.assertEqual(prompt.calls, [])
        self.assertIn("la luce in studio", prompt.text.lower())
        self.assertEqual((await self.simulate("La luce in studio")).targets, ("studio",))
        await self.simulate("Accendi alluce di studio")
        conflict = await self.simulate("La luce in studio Hobby")
        self.assertIn("clarification-conflict", conflict.issues)
        self.assertEqual(conflict.calls, [])
        self.assertFalse(self.model)

    async def test_authorized_alias_takes_precedence_over_suspected_error(self):
        light = Entity("light.desk", "Alluce di studio")
        self.state.hass_info.entities[light.entity_id] = light
        self.state.tools["devices"] = tool("devices", {light.name: [light.entity_id]})
        self.assertEqual((await self.simulate("Accendi alluce di studio")).targets, ("light.desk",))


class AreaLightFastPathTests(unittest.TestCase):
    def setUp(self):
        self.state, self.script = area_setup()
        self.path = LightFastPath()

    def recognize(self, text, last_targets=()):
        return self.path.recognize(self.state, text, "it", last_targets=last_targets)

    def test_complete_commands_validate_as_one_call_for_the_exact_room(self):
        for text, room, name, brightness in (
            ("Accendi la luce in studio", "studio", "Studio", 100),
            ("Spegni la luce in studio Hobby", "studio_hobby", "Studio Hobby", 0),
            ("Accendi le luci del corridoio", "corridoio", "Corridoio", 100),
        ):
            with self.subTest(text=text):
                proposed = ("regola_luminosita", {"stanza": name, "luminosita": brightness})
                calls, issues = validate_proposals(self.state, text, [proposed])
                self.assertFalse(issues, issues)
                self.assertEqual(len(calls), 1)
                self.assertEqual(calls[0].variables, {"stanza": room, "luminosita": brightness})
                match = self.recognize(text)
                self.assertIsNotNone(match)
                self.assertEqual(match.proposal, proposed)
                self.assertEqual(match.target, room)

    def test_incomplete_or_qualified_requests_do_not_select_an_area(self):
        for text in (
            "Accendi Studio", "Spegni Corridoio", "Accendi la luce Studio", "Studio",
            "Accendi la luce in studio Helen", "Accendi la luce in studio al 30%",
            "Accendi la luce in studio?", "Se torno accendi la luce in studio",
            "Accendi la luce in studio e corridoio", "Accendi la lampada in studio", "Spegnila",
        ):
            with self.subTest(text=text):
                self.assertIsNone(self.recognize(text, last_targets=("studio",)))

    def test_percentage_requires_explicit_values_single_authorized_route_and_exact_room(self):
        for text in (
            "Imposta la luminosità dello studio al 101%", "Imposta la luminosità dello studio a -30%",
            "Imposta la luminosità dello studio al 30", "Imposta la luminosità dello studio a 22 gradi",
            "Imposta la luminosità dello studio Obby al 30%", "Imposta la luminosità al 30%",
            "Imposta la luminosità dello studio al 30%?", "Non impostare la luminosità dello studio al 30%",
            "Imposta la luminosità dello studio e corridoio al 30%", "Imposta la luminosità al 20 o 30%",
        ):
            self.assertIsNone(self.recognize(text), text)
        text = "Imposta la luminosità dello studio al 30%"
        self.assertIsNone(self.path.recognize(self.state, text, "en"))
        for reason in ("no set", "two routes", "other unit", "ambiguous alias"):
            state, script = area_setup()
            if reason == "no set":
                del script.intent_actions["set"]
            elif reason == "other unit":
                script.field_units["luminosita"] = "degrees"
            elif reason == "two routes":
                state.tools["extra"] = deepcopy(script)
            else:
                state.tools["devices"] = tool("devices", {"Studio": ["light.desk"]})
            self.assertIsNone(LightFastPath().recognize(state, text, "it"), reason)

    def test_conflicting_brightness_unit_is_rejected_even_for_model_proposals(self):
        self.script.field_units["luminosita"] = "kelvin"
        text = "Accendi la luce in studio"
        self.assertIsNone(self.recognize(text))
        _, issues = validate_proposals(self.state, text, [
            (self.script.name, {"stanza": "Studio", "luminosita": 100})])
        self.assertIn("unit-mismatch:luminosita", issues)

    def test_requires_an_area_selector_and_explicit_valid_light_signatures(self):
        changes = {
            "selector excludes room": lambda state, script, params:
                script.field_targets["stanza"].remove("studio"),
            "unknown area": lambda state, script, params: state.hass_info.areas.pop("studio"),
            "entity selector": lambda state, script, params: script.field_kinds.update(stanza="entity"),
            "mixed domains": lambda state, script, params: script.capability_domains.add("switch"),
            "unspecified domain": lambda state, script, params: script.capability_domains.clear(),
            "missing off signature": lambda state, script, params: script.intent_actions.pop("off"),
            "boolean brightness": lambda state, script, params:
                script.intent_actions["off"].update(luminosita=False),
            "partial brightness": lambda state, script, params: script.intent_actions["on"].update(luminosita=80),
            "optional room": lambda state, script, params: params["required"].clear(),
            "selector range": lambda state, script, params: params["properties"]["luminosita"].update(maximum=80),
        }
        for reason, change in changes.items():
            with self.subTest(reason=reason):
                current, script = area_setup()
                change(current, script, script.tool["function"]["parameters"])
                self.assertIsNone(LightFastPath().recognize(current, "Accendi la luce in studio", "it"))

    def test_no_proposal_for_two_area_tools_authorized_for_the_same_room(self):
        alternative = deepcopy(self.script)
        alternative.name = "alternativa"
        alternative.name_map = {"stanza": {"Sala studio": ["studio"]}}
        self.state.tools = {**self.state.tools, alternative.name: alternative}
        self.assertIsNone(self.recognize("Accendi la luce in studio"))

    def test_no_proposal_when_area_alias_collides_with_a_light_alias(self):
        light = Entity("light.desk", "Studio")
        self.state.hass_info.entities[light.entity_id] = light
        self.state.tools["devices"] = tool("devices", {"Studio": [light.entity_id]})
        self.assertIsNone(self.recognize("Accendi la luce in studio"))

    def test_no_proposal_when_longer_known_alias_overlaps_the_room(self):
        light = Entity("light.desk", "In Studio")
        self.state.hass_info.catalog_entities[light.entity_id] = light
        self.assertIsNone(self.recognize("Accendi la luce in studio"))

    def test_no_proposal_when_full_room_phrase_matches_an_entity_route(self):
        light = Entity("light.desk", "Le luci del corridoio")
        self.state.hass_info.entities[light.entity_id] = light
        self.state.tools["devices"] = tool("devices", {light.name: [light.entity_id]})
        self.assertIsNone(self.recognize("Accendi le luci del corridoio"))

    def test_area_tool_preserves_distinct_entity_commands_and_references(self):
        light = Entity("light.desk", "Scrivania")
        self.state.hass_info.entities[light.entity_id] = light
        self.state.tools["devices"] = tool("devices", {light.name: [light.entity_id]})
        self.assertEqual(self.recognize("Accendi la luce in scrivania").target, light.entity_id)
        self.assertEqual(self.recognize("Spegnila", last_targets=(light.entity_id,)).target, light.entity_id)

"""An area and its sole switch_as_x light can have the same Italian name."""

import tempfile
import unittest
from copy import deepcopy
from pathlib import Path
from unittest.mock import Mock, AsyncMock

import voice_aliases
from action_validation import catalog_aliases, single_light_area, validate_proposals
from const import AppState
from conversation import ConversationCoordinator
from fast_intents import LightFastPath
from models import Area, Entity, Floor
from test_fast_areas import area_setup
from test_phase7_planning import InlineExecutor
from tool_mapping import HomeGeometry


AREA = "outside"
LIGHT = "light.outdoor"
LABEL = "Luce fuori"


def outdoor():
    state, tool = area_setup()
    info = state.hass_info
    info.areas[AREA] = Area(AREA, LABEL)
    info.device_names["relay"] = LABEL
    info.entities[LIGHT] = Entity(LIGHT, LABEL, area_id=AREA, device_id="relay", platform="switch_as_x")
    info.catalog_entities = {
        LIGHT: deepcopy(info.entities[LIGHT]),
        "switch.relay": Entity("switch.relay", LABEL, area_id=AREA, device_id="relay", platform="zha"),
        "button.identify": Entity("button.identify", "Identify", area_id=AREA, device_id="relay"),
    }
    tool.name_map["stanza"][LABEL] = [AREA]
    tool.field_targets["stanza"].append(AREA)
    tool.tool["function"]["parameters"]["properties"]["stanza"]["enum"].append(LABEL)
    tool.exposed = True
    state = AppState(Mock(call_service=AsyncMock()), info, state.tools, Mock(), InlineExecutor(),
                     all_tools=[tool], overrides_path=Path("unused.yaml"))
    state.set_home_info(info)
    state.recognizer.get_tool_calls_with_history.return_value = ([], "")
    state.overrides.scripts.actions[tool.name] = tool.intent_actions
    state.overrides.scripts.domains[tool.name] = tool.capability_domains
    return state, tool


class NamedLightAreaTests(unittest.IsolatedAsyncioTestCase):
    async def test_saved_local_label_works_alongside_original_with_same_safeguards(self):
        state, _ = outdoor()
        with tempfile.TemporaryDirectory() as root:
            state.overrides_path = Path(root) / "overrides.yaml"
            request = voice_aliases.propose(
                state, "Quando dico luce esterna intendo Luce fuori.", (), 60, "test")
            voice_aliases.save(state, request)
            self.assertTrue(state.overrides_path.is_file())
            agent = ConversationCoordinator(state)
            for label in ("luce esterna", "luce fuori"):
                plan = await agent.handle("phone", "Accendi " + label, "it", dry_run=True)
                self.assertEqual(plan.targets, (AREA,), plan.issues)
                self.assertEqual(plan._direct_light.light, LIGHT)
            state.hass_info.catalog_entities["light.b"] = Entity("light.b", "Seconda", area_id=AREA)
            self.assertIsNone(LightFastPath().recognize(state, "Accendi luce esterna", "it"))
        state.hass.call_service.assert_not_called()

    async def test_existing_name_needs_no_alias_and_new_name_accepts_a_short_answer(self):
        state, _ = outdoor()
        agent = ConversationCoordinator(state)

        async def say(text):
            return await agent.handle("phone", text, "it", dry_run=True)

        reply = await say("Quando dico luce fuori, intendo quella esterna.")
        self.assertEqual(reply.kind, "reply")
        self.assertIn("già disponibile", reply.text)
        self.assertIn("Accendi luce fuori", reply.text)
        self.assertEqual((await say("Accendi luce fuori.")).targets, (AREA,))
        for label in ("Luce fuori.", "La luce fuori."):
            request = await say("Quando dico luce esterna, intendo quella esterna.")
            self.assertEqual(request.kind, "clarify")
            self.assertIn("luce esterna", request.text)
            confirm = await say(label)
            self.assertEqual(confirm.kind, "clarify", confirm.text)
            self.assertIn("luce esterna", confirm.text)
            self.assertIn("luce fuori", confirm.text.lower())
            self.assertEqual((await say("No")).kind, "cancelled")
        state.recognizer.get_tool_calls_with_history.assert_not_called()
        state.hass.call_service.assert_not_called()

    async def test_plain_light_label_on_off_uses_one_exact_existing_area_script(self):
        state, tool = outdoor()
        agent = ConversationCoordinator(state)
        for text, value in (("Accendi luce fuori.", 100), ("Accendi la luce fuori", 100),
                            ("Spegni luce fuori", 0), ("Spegni la luce fuori!", 0)):
            with self.subTest(text=text):
                plan = await agent.handle("phone", text, "it", dry_run=True)
                self.assertEqual(plan.kind, "action", plan.issues)
                self.assertEqual(plan.targets, (AREA,))
                self.assertEqual(len(plan.calls), 1)
                self.assertEqual(plan.calls[0].tool_id, tool.name)
                self.assertEqual(plan.calls[0].variables, {"stanza": AREA, "luminosita": value})
        state.recognizer.get_tool_calls_with_history.assert_not_called()
        state.hass.call_service.assert_not_called()

    def test_ambiguity_hidden_lights_and_groups_block_direct_commands_and_model(self):
        for case in ("different-device", "second-hidden-light", "hidden", "group", "other-room",
                     "other-floor", "unknown", "competing-script", "conflicting-snapshots",
                     "reversed-on", "different-area", "unrelated-label"):
            with self.subTest(case=case):
                state, tool = outdoor()
                info = state.hass_info
                if case == "different-device":
                    info.catalog_entities["switch.relay"].device_id = "unrelated"
                elif case == "second-hidden-light":
                    info.catalog_entities["light.b"] = Entity("light.b", "Seconda", area_id=AREA)
                elif case == "hidden":
                    del info.entities[LIGHT]
                elif case == "group":
                    info.entities[LIGHT].platform = "group"
                elif case == "other-room":
                    info.entities[LIGHT].area_id = "studio"
                elif case == "other-floor":
                    info.floors["deck"] = Floor("deck", LABEL)
                elif case == "different-area":
                    info.areas["studio"].aliases = [LABEL]
                elif case == "conflicting-snapshots":
                    info.catalog_entities["light.b"] = Entity("light.b", "Seconda", area_id=AREA)
                    info.entities["light.b"] = Entity("light.b", "Seconda", area_id="studio")
                elif case == "reversed-on":
                    tool.intent_actions["on"] = {"luminosita": 0}
                elif case == "unrelated-label":
                    info.entities[LIGHT].name = "Piantana"
                    info.catalog_entities[LIGHT].name = "Piantana"
                    info.device_names = {}
                elif case == "unknown":
                    tool.name_map["stanza"][LABEL].append("invalid")
                else:
                    state.tools["other"] = deepcopy(tool)
                state.geometry = HomeGeometry.from_info(info)
                text = "Accendi luce fuori"
                self.assertIsNone(LightFastPath().recognize(state, text, "it"))
                _, issues = validate_proposals(state, text, [(tool.name, {"stanza": LABEL, "luminosita": 100})])
                self.assertTrue(issues, case)

    def test_longer_alias_and_alternative_proposals_cannot_override_direct_request(self):
        state, tool = outdoor()
        text = "Accendi la luce fuori"
        args = {"stanza": LABEL, "luminosita": 100}
        other = deepcopy(tool)
        other.capability_domains = {"light", "switch"}
        state.tools["other"] = other
        for proposals in ([("other", args)], [(tool.name, args), (tool.name, args)]):
            self.assertTrue(validate_proposals(state, text, proposals)[1])
        del state.tools["other"]
        tool.name_map["stanza"]["La luce fuori"] = ["studio"]
        self.assertIsNone(LightFastPath().recognize(state, text, "it"))
        for label in ("La luce fuori", LABEL):
            proposed = [(tool.name, {**args, "stanza": label})]
            self.assertTrue(validate_proposals(state, text, proposed)[1])

    async def test_real_dispatch_rechecks_current_light_and_refuses_changed_area(self):
        for case in ("another", "replaced", "unreachable", "same"):
            state, tool = outdoor()
            fresh = deepcopy(state.hass_info)
            if case in ("another", "replaced"):
                new = Entity("light.b", LABEL, area_id=AREA)
                if case == "replaced":
                    fresh.entities.clear()
                    fresh.catalog_entities.clear()
                fresh.entities["light.b"] = new
            state.hass.get_home_info = AsyncMock(return_value=fresh)
            if case == "unreachable":
                state.hass.get_home_info.side_effect = TimeoutError()
            result = await ConversationCoordinator(state).handle("phone", "Accendi luce fuori", "it")
            state.hass.get_home_info.assert_awaited_once()
            if case == "same":
                self.assertEqual(result.kind, "accepted")
                state.hass.call_service.assert_awaited_once()
            else:
                self.assertNotEqual(result.kind, "accepted")
                state.hass.call_service.assert_not_awaited()

    def test_separate_room_and_unrelated_utterances_stay_out_of_shortcut(self):
        state, tool = outdoor()
        path = LightFastPath()
        for text in ("Non accendere luce fuori", "Accendi luce fuori e studio",
                     "Accendi luce fuori?", "Accendi studio", "Spegni esterno",
                     "Accendi luce fuori domani", "Ho detto accendi luce fuori"):
            self.assertIsNone(path.recognize(state, text, "it"), text)
        _, issues = validate_proposals(state, "Accendi luce fuori",
                                      [(tool.name, {"stanza": "Studio", "luminosita": 100})])
        self.assertTrue(issues)

    def test_new_label_cannot_name_an_unrelated_device(self):
        state, _ = outdoor()
        aliases = catalog_aliases(state)
        key = ("luce", "fuori")
        self.assertEqual(single_light_area(state, key, aliases[key]), AREA)
        self.assertIsNone(single_light_area(state, key, aliases[key] | {"unrelated"}))
        self.assertIsNone(single_light_area(state, ("fuori",), aliases[key]))

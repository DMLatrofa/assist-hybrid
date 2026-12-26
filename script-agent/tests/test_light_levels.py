"""Absolute light levels select one verified entity, including after a color turn."""
import unittest
from dataclasses import replace

from action_validation import validate_proposals
from conversation import ConversationCoordinator
from models import Entity
from test_named_devices import DESK, CORRIDOR, LIGHTS, MEMBERS, adapter
from test_studio_colors import fixture as color_fixture

SCRIPT = "script_agent_intensita_luci"
HOBBY = "light.esempio_hobby"
FLOOR = "light.luce_salone"
LABELS = {"scrivania": [DESK], "esempio_hobby": [HOBBY], "Luce piantana": [FLOOR], "LED corridoio": [CORRIDOR]}


def fixture():
    state = color_fixture()
    info = state.hass_info
    labels = dict(state.tools[LIGHTS].name_map["target"])
    labels["LED corridoio"] = [CORRIDOR]
    state.tools[LIGHTS] = adapter(LIGHTS, labels, [v[0] for v in labels.values()])
    for target in (DESK, HOBBY, FLOOR, CORRIDOR, *MEMBERS):
        for catalog in (info.entities, info.catalog_entities):
            lamp = catalog[target]
            catalog[target] = replace(lamp, attributes={**lamp.attributes,
                "supported_color_modes": ["xy", "color_temp"] if target in (CORRIDOR, *MEMBERS)
                else ["hs", "color_temp"]})
    for member in MEMBERS:
        del info.entities[member]
    state.set_home_info(info)
    tool = adapter(SCRIPT, {k: v.copy() for k, v in LABELS.items()}, [v[0] for v in LABELS.values()])
    params = tool.tool["function"]["parameters"]
    del params["properties"]["action"]
    params["properties"]["luminosita"] = {"type": "number", "minimum": 0, "maximum": 100}
    params["required"] = ["target", "luminosita"]
    tool.field_units = {"luminosita": "percent"}
    tool.exposed = False
    tool.intent_actions = {"set": {}}
    tool.capability_domains = {"light"}
    state.tools[SCRIPT] = tool
    state.overrides.scripts.enabled.add(SCRIPT)
    return state


class LevelTests(unittest.IsolatedAsyncioTestCase):
    async def test_level_names_words_and_boundaries(self):
        state = fixture()
        coord = ConversationCoordinator(state)
        for text, value, target in [
            ("luce studio al 10%", 10, DESK),
            ("Luce studio 20 %.", 20, DESK),
            ("Imposta la luminosità dello Studio al 20 percent", 20, DESK),
            ("Imposta la luminosità dello Studio al 20%", 20, DESK),
            ("Metti la luce dello studio al venti per cento.", 20, DESK),
            ("Porta la lampadina in studio al dieci percento", 10, DESK),
            ("Regola l'intensità della luce dello studio al 13%", 13, DESK),
            ("Intensità studio al ventitré per cento", 23, DESK),
            ("Scrivania al 100%", 100, DESK),
            ("Accendi lo studio all'1%", 1, DESK),
            ("studio allo zero per cento", 0, DESK),
            ("luce studio Hobby al 20%", 20, HOBBY),
            ("lo studio Hobby al 42%", 42, HOBBY),
            ("Porta la piantana al 60%", 60, FLOOR),
            ("Imposta la luminosità della piantana all’80%", 80, FLOOR),
            ("Corridoio al 90%", 90, CORRIDOR),
            ("luci del corridoio al 30%", 30, CORRIDOR),
            ("I led del corridoio al cinquanta per cento", 50, CORRIDOR),
        ]:
            with self.subTest(text=text):
                plan = await coord.handle("chat", text, "it-IT", dry_run=True)
                self.assertEqual(plan.kind, "action", (plan.issues, plan.text))
                self.assertEqual(plan.targets, (target,))
                self.assertEqual([(c.tool_id, c.variables) for c in plan.calls],
                                 [(SCRIPT, {"target": target, "luminosita": value})])
                self.assertIn(f"{value}%", plan._command)
                self.assertNotIn("light.", plan._command)
        state.hass.call_service.assert_not_called()
        state.recognizer.get_tool_calls_with_history.assert_not_called()

    async def test_followups_only_after_last_single_light_in_scope(self):
        state = fixture()
        coord = ConversationCoordinator(state)
        for first, target in [("Luce studio magenta", DESK), ("Luce studio bianca", DESK),
                              ("Accendi studio Hobby", HOBBY), ("Accendi la piantana", FLOOR),
                              ("Accendi il corridoio", CORRIDOR)]:
            plan = await coord.handle(first, first, "it", dry_run=True)
            self.assertEqual(plan.targets, (target,))
            for followup, expected in [("e al 20%", 20), ("10%", 10), ("Mettila al 40%", 40),
                                       ("ora al 25 per cento", 25), ("Luminosità al 35%", 35)]:
                plan = await coord.handle(first, followup, "it", dry_run=True)
                self.assertEqual(plan.targets, (target,), (first, followup, plan.text))
                self.assertEqual(plan.calls[0].variables, {"target": target, "luminosita": expected})
        for key in ("unrelated", "new", "scope", "config"):
            if key != "new":
                await coord.handle(key, "luce studio al 80%", "it", dry_run=True)
            if key == "unrelated":
                await coord.handle(key, "annulla", "it", dry_run=True)
            if key == "config":
                state.configuration_revision += 1
            plan = await coord.handle(key, "20%", "it", dry_run=key != "scope")
            self.assertEqual(plan.kind, "clarify", key)
            self.assertFalse(plan.calls)
        state.hass.call_service.assert_not_awaited()

    async def test_missing_lamp_resolved_once_in_same_chat(self):
        state = fixture()
        coord = ConversationCoordinator(state)
        first = await coord.handle("one", "20%", "it", dry_run=True)
        self.assertEqual(first.kind, "clarify")
        self.assertIn("20%", first.text)
        self.assertFalse((await coord.handle("other", "lo studio", "it", dry_run=True)).calls)
        answer = await coord.handle("one", "Lo studio.", "it", dry_run=True)
        self.assertEqual(answer.targets, (DESK,), answer.text)
        self.assertEqual(answer.calls[0].variables, {"target": DESK, "luminosita": 20})
        state.hass.call_service.assert_not_awaited()

    async def test_reject_ambiguous_values_unsupported_and_altered_targets(self):
        for text in ("Luce studio al 10/20%", "Studio al 10% o al 20%", "Luce studio al 120%",
                     "Luce studio al -5%", "Luce studio al 2,5%", "Luce studio al 3.5%",
                     "Alza luce studio del 10%", "Abbassala del 20%", "Luce studio al 20%?",
                     "Alza studio 20%", "Abbassa la piantana 10%", "Accendi studio allo 0%",
                     "Non mettere lo studio al 10%", "Luce studio Obby al 12%",
                     "Luce studio e piantana al 10%", "Scrivania magenta al 20%",
                     "Metti la luce della cucina al 10%", "Luce salone al 20%",
                     "Led corridoio porta al 20%", "Display studio al 10%", "Luce studio al 10% domani"):
            state = fixture()
            plan = await ConversationCoordinator(state).handle("bad", text, "it")
            self.assertNotIn(plan.kind, ("accepted", "action"), text)
            state.hass.call_service.assert_not_called()
            state.recognizer.get_tool_calls_with_history.assert_not_called()

    async def test_exact_collision_as_direct_request_or_answer(self):
        for noun in ("luce studio", "luce dello studio", "lampada studio Hobby", "luci del corridoio"):
            s = fixture()
            s.hass_info.catalog_entities["light.b"] = Entity("light.b", noun)
            c = ConversationCoordinator(s)
            for text in (f"{noun} al 20%", "20%", noun):
                plan = await c.handle("session", text, "it")
                self.assertFalse(plan.calls, (text, plan.issues))
            s.hass.call_service.assert_not_awaited()

    async def test_revalidate_capabilities_selector_alias_and_group(self):
        for fault in ("script", "unit", "public", "unmapped", "unexposed", "modes", "area", "group",
                      "ambiguous", "conflict", "member", "member-mode", "wrong-entity"):
            s = fixture()
            info = s.hass_info
            tool = s.tools[SCRIPT]
            if fault == "script":
                del s.tools[SCRIPT]
            elif fault == "unit":
                tool.field_units["luminosita"] = "degrees"
            elif fault == "public":
                tool.exposed = True
            elif fault == "unmapped":
                tool.name_map["target"]["scrivania"] = [HOBBY]
            elif fault == "unexposed":
                del info.entities[DESK]
            elif fault == "modes":
                info.entities[DESK].attributes["supported_color_modes"] = ["onoff"]
            elif fault == "area":
                info.entities[DESK].area_id = "studio_hobby"
            elif fault == "group":
                info.entities[DESK].platform = "group"
            elif fault == "ambiguous":
                info.catalog_entities["light.b"] = Entity("light.b", "Luce Studio")
            elif fault == "conflict":
                info.entities["switch.luce_studio"] = info.catalog_entities["switch.luce_studio"]
            elif fault == "member":
                info.entities[CORRIDOR].attributes["entity_id"] = [MEMBERS[0], DESK]
            elif fault == "member-mode":
                info.catalog_entities[MEMBERS[1]].attributes["supported_color_modes"] = ["onoff"]
            elif fault == "wrong-entity":
                tool.field_targets["target"].append("switch.luce_studio")
            text = "Corridoio al 20%" if fault.startswith("member") else "Luce studio al 20%"
            plan = await ConversationCoordinator(s).handle("bad", text, "it")
            self.assertFalse(plan.calls, fault)
            s.hass.call_service.assert_not_called()
            s.recognizer.get_tool_calls_with_history.assert_not_called()

    async def test_validate_proposal_rejects_substitutions_and_deduplicate_live(self):
        state = fixture()
        text = "Luce studio al 10%"
        ok = (SCRIPT, {"target": "scrivania", "luminosita": 10})
        for proposed in ([ok, ok], [(SCRIPT, {**ok[1], "luminosita": 10.0})],
                         [(SCRIPT, {**ok[1], "luminosita": 20})],
                         [(SCRIPT, {**ok[1], "target": "esempio_hobby"})],
                         [(SCRIPT, {**ok[1], "color": "blue"})],
                         [("regola_luminosita", {"stanza": "studio", "luminosita": 10})]):
            self.assertTrue(validate_proposals(state, text, proposed)[1])
        self.assertTrue(validate_proposals(state, "Accendi studio", [ok])[1])
        self.assertTrue(validate_proposals(state, "Imposta terrazzo al 10%",
                                           [("regola_luminosita", {"stanza": "Studio", "luminosita": 10})])[1])
        state.provider_config.tools.kind = "api"
        coord = ConversationCoordinator(state)
        for _ in range(2):
            plan = await coord.handle("live", text, "it", turn_id="same")
            self.assertEqual(plan.kind, "accepted", plan.issues)
        state.hass.call_service.assert_awaited_once()
        data = state.hass.call_service.await_args.kwargs
        self.assertEqual(data["target"], {"entity_id": "script." + SCRIPT})
        self.assertEqual(data["service_data"]["variables"], {"target": DESK, "luminosita": 10})
        self.assertEqual(data["availability"].required, (DESK,))
        state.recognizer.get_tool_calls_with_history.assert_not_called()

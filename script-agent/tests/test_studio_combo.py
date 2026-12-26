"""One verified Studio request yields one color-and-brightness call."""

import unittest

import light_levels
import studio_palette
import studio_white
from models import Entity
from studio_combo import SCRIPT, parse, proposal, validate
from test_light_levels import HOBBY, fixture as level_fixture
from test_named_devices import DESK, adapter

COLOR = "Luce studio magenta al 20%"
WHITE = "Scrivania bianca al venti per cento"
SHADE = "Luce studio viola tendente al rosa al 30%"


def fixture():
    state = level_fixture()
    tool = adapter(SCRIPT, {"scrivania": [DESK]}, [DESK])
    params = tool.tool["function"]["parameters"]
    del params["properties"]["action"]
    for key, low, high in (("luminosita", 1, 100), ("kelvin", 2700, 6500),
                           ("tonalita", 0, 359), ("saturazione", 1, 100)):
        params["properties"][key] = {"type": "number", "minimum": low, "maximum": high}
    params["required"] = ["luminosita", "target"]
    tool.field_units = {"luminosita": "percent", "kelvin": "kelvin"}
    tool.exposed = False
    tool.intent_actions = {"set": {}}
    tool.capability_domains = {"light"}
    state.tools[SCRIPT] = tool
    state.overrides.scripts.enabled.add(SCRIPT)
    return state


class ComboTests(unittest.TestCase):
    def test_parse_reuses_color_grammar_and_absolute_percentage(self):
        for utterance, expected in (
                (COLOR, ("magenta", None, 20, "luce studio magenta")),
                (WHITE, (None, 2700, 20, "scrivania bianca")),
                (SHADE, ("viola tendente al rosa", None, 30, "luce studio viola tendente al rosa")),
                ("Imposta la luce dello studio su bianco neutro all’1%!",
                 (None, 4000, 1, "imposta la luce dello studio su bianco neutro")),
                ("Metti scrivania fucsia al cento percento.",
                 ("magenta", None, 100, "metti scrivania fucsia"))):
            with self.subTest(utterance=utterance):
                combo = parse(utterance)
                self.assertIsNotNone(combo)
                self.assertEqual((combo.shade, combo.kelvin, combo.percent, combo.base), expected)

    def test_reject_incomplete_ambiguous_and_out_of_scope_requests(self):
        for utterance in (
                "Scrivania al 20%", "Luce studio magenta", "Luce studio magenta al 0%",
                "Luce studio magenta allo zero per cento", "Luce studio magenta al 101%",
                "Luce studio magenta al -5%", "Luce studio magenta al 2,5%",
                "Luce studio magenta al 20%?", "Non mettere luce studio magenta al 20%",
                "Luce studio magenta e luce cucina al 20%", "Luce studio magenta. Al 20%",
                "Luce studio magenta al 20% o al 30%", "Luce studio magenta al 20% e spegni il bagno",
                "Luce studio Hobby magenta al 20%", "Piantana magenta al 20%",
                "Luce studio rosso o blu al 20%", "Scrivania a 2700 kelvin al 20%"):
            with self.subTest(utterance=utterance):
                self.assertIsNone(parse(utterance))

    def test_maps_one_exact_proposal_per_branch(self):
        state = fixture()
        for utterance, hs, args in (
                (COLOR, (150, 70), {"tonalita": 300, "saturazione": 100, "luminosita": 20}),
                (WHITE, None, {"kelvin": 2700, "luminosita": 20}),
                (SHADE, (315, 80), {"tonalita": 315, "saturazione": 80, "luminosita": 30})):
            with self.subTest(utterance=utterance):
                proposed = proposal(parse(utterance), hs)
                self.assertEqual(proposed, (SCRIPT, {**args, "target": "scrivania"}))
                calls, issues = validate(state, utterance, [proposed], hs)
                self.assertFalse(issues)
                self.assertEqual([(call.tool_id, call.variables) for call in calls],
                                 [(SCRIPT, {**args, "target": DESK})])
        state.hass.call_service.assert_not_called()

    def test_reject_changed_proposals_and_unverified_shades(self):
        state = fixture()
        good = proposal(parse(COLOR))
        for changed in ({"tonalita": 299}, {"saturazione": 99}, {"luminosita": 20.0},
                        {"saturazione": 100.0}, {"luminosita": 19}, {"target": DESK},
                        {"target": "esempio_studio"}, {"target": "studio"}, {"kelvin": 2700}):
            with self.subTest(changed=changed):
                self.assertEqual(validate(state, COLOR, [(SCRIPT, {**good[1], **changed})]),
                                 ([], ["invalid-studio-combo"]))
        for calls in ([], [good, good], [(studio_palette.SCRIPT, good[1])]):
            self.assertFalse(validate(state, COLOR, calls)[0])
        self.assertFalse(validate(state, "Luce studio magenta", [good])[0])
        white = proposal(parse(WHITE))
        for changed in ({"kelvin": 2700.0}, {"kelvin": 4000}, {"tonalita": 300, "saturazione": 100}):
            self.assertFalse(validate(state, WHITE, [(SCRIPT, {**white[1], **changed})])[0])
        self.assertFalse(validate(state, "Scrivania bianca all'1%", [
            (SCRIPT, {**white[1], "luminosita": True})])[0])
        free = proposal(parse(SHADE), (315, 80))
        for hs in (None, (315, 81), (180, 90), (315.0, 80), (315, 0)):
            self.assertFalse(validate(state, SHADE, [free], hs)[0])

    def test_aliases_only_admit_the_pinned_light(self):
        state = fixture()
        tool = state.tools[SCRIPT]
        tool.name_map["target"]["esempio_studio"] = [DESK]
        tool.tool["function"]["parameters"]["properties"]["target"]["enum"].append("esempio_studio")
        good = proposal(parse(COLOR))
        self.assertTrue(validate(state, COLOR, [good])[0])
        self.assertFalse(validate(state, COLOR, [(SCRIPT, {**good[1], "target": "esempio_studio"})])[0])
        tool.name_map["target"]["esempio_studio"].append(HOBBY)
        self.assertFalse(validate(state, COLOR, [good])[0])

    def test_rechecks_schema_authorities_modes_and_alias_conflicts(self):
        for fault in ("absent", "visible", "unit", "range", "required", "selector", "kind",
                      "action", "domain", "brightness", "color", "white", "hs", "kelvin",
                      "group", "room", "ambiguous"):
            with self.subTest(fault=fault):
                state = fixture()
                info = state.hass_info
                tool = state.tools[SCRIPT]
                params = tool.tool["function"]["parameters"]
                lamp = info.entities[DESK]
                text = WHITE if fault in {"white", "kelvin"} else COLOR
                if fault == "absent":
                    del state.tools[SCRIPT]
                elif fault == "visible":
                    tool.exposed = True
                elif fault == "unit":
                    tool.field_units["kelvin"] = "degrees"
                elif fault == "range":
                    params["properties"]["luminosita"]["minimum"] = 0
                elif fault == "required":
                    params["required"].append("kelvin")
                elif fault == "selector":
                    tool.field_targets["target"].append(HOBBY)
                elif fault == "kind":
                    tool.field_kinds["target"] = "area"
                elif fault == "action":
                    tool.intent_actions = {"on": {}}
                elif fault == "domain":
                    tool.capability_domains.add("switch")
                elif fault == "brightness":
                    del state.tools[light_levels.SCRIPT]
                elif fault == "color":
                    del state.tools[studio_palette.SCRIPT]
                elif fault == "white":
                    del state.tools[studio_white.SCRIPT]
                elif fault == "hs":
                    lamp.attributes["supported_color_modes"] = ["color_temp"]
                elif fault == "kelvin":
                    lamp.attributes["min_color_temp_kelvin"] = 3000
                elif fault == "group":
                    lamp.platform = "group"
                elif fault == "room":
                    lamp.area_id = "studio_hobby"
                elif fault == "ambiguous":
                    info.catalog_entities["light.ambiguous"] = Entity("light.ambiguous", COLOR)
                self.assertEqual(validate(state, text, [proposal(parse(text))]),
                                 ([], ["invalid-studio-combo"]))
                state.hass.call_service.assert_not_called()

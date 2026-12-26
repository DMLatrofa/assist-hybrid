import unittest
from types import SimpleNamespace
from hass_api import Tool, HomeAssistantInfo, catalog_from_registry
from models import Area, Floor
from tool_mapping import HomeGeometry
from action_validation import validate_proposals
from overrides import load
from tempfile import TemporaryDirectory
from pathlib import Path


def script(name, kind, target, label, params, actions):
    properties = {target: {"type": "string"}, **params}
    return Tool(name=name, tool={"function": {"parameters": {"properties": properties,
        "required": [target]}}}, name_map={target: {label: [label.lower()]}},
        field_kinds={target: kind}, intent_actions=actions)


class Phase2RegressionTests(unittest.TestCase):
    def setUp(self):
        entries = [
            {"entity_id": "light.uno", "name": "Uno", "area_id": "corridoio", "aliases": [None, "Scrivania", 8]},
            {"entity_id": "light.due", "name": "Due", "area_id": "corridoio"},
            {"entity_id": "light.gruppo", "name": "Gruppo corridoio", "platform": "group"},
            {"entity_id": "light.ripostiglio", "name": "Lampada interna", "area_id": "ripostiglio"},
        ]
        catalog = catalog_from_registry(entries, {}, {"light.gruppo": {"attributes": {
            "entity_id": ["light.uno", "light.due"]}}})
        self.info = HomeAssistantInfo(states={}, entities={
            key: catalog[key] for key in ("light.gruppo", "light.ripostiglio")},
            catalog_entities=catalog, areas={
                "corridoio": Area("corridoio", "Corridoio", [None, 3]),
                "ripostiglio": Area("ripostiglio", "Ripostiglio"),
            },
            floors={"piano": Floor("piano", "Piano", [None, 3])})
        self.area = script("test_assist_regola_luminosita", "area", "stanza", "Corridoio",
            {"luminosita": {"type": "integer", "minimum": 0, "maximum": 100}},
            {"on": {"luminosita": 100}, "off": {"luminosita": 0}, "set": {}})
        self.area.name_map = {"stanza": {"Corridoio": ["corridoio"], "Ripostiglio": ["ripostiglio"]}}
        self.area.field_units = {"luminosita": "percent"}
        self.area.capability_domains = {"light"}
        self.group = script("group_control", "entity", "target", "Gruppo corridoio",
            {"action": {"type": "string"}}, {"on": {"action": "on"}})
        self.group.name_map = {"target": {"Gruppo corridoio": ["light.gruppo"]}}
        self.group.capability_domains = {"light"}
        self.state = SimpleNamespace(hass_info=self.info, geometry=HomeGeometry.from_info(self.info),
            tools={self.area.name: self.area, self.group.name: self.group})

    def test_registry_aliases_and_config_are_clean(self):
        self.assertEqual(self.info.catalog_entities["light.uno"].aliases, ["Scrivania"])
        self.assertEqual(self.info.areas["corridoio"].aliases, [])
        self.assertEqual(self.info.floors["piano"].aliases, [])
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "config.yaml"
            path.write_text("names:\n  device:\n    dev: [null, 4, ' Scrivania ']\n")
            self.assertEqual(load(path).names.device["dev"], ["Scrivania"])

    def test_italian_units_and_fixed_actions(self):
        for text, value, valid in [
            ("metti Ripostiglio al 30%", 30, True),
            ("regola la luminosità del Ripostiglio al 55 per cento", 55, True),
            ("regola la luminosità del Ripostiglio al 55 per cento", 45, False),
            ("regola la luminosità del Ripostiglio", 55, False),
            ("metti Ripostiglio al 30%", 40, False),
            ("metti Ripostiglio a 30 gradi", 30, False),
            ("accendi Ripostiglio", 100, True),
            ("spegni Ripostiglio", 0, True),
        ]:
            with self.subTest(text=text, value=value):
                _, issues = validate_proposals(self.state, text, [(self.area.name, {
                    "stanza": "Ripostiglio", "luminosita": value})])
                self.assertEqual(not issues, valid, issues)

    def test_domain_bound_to_tool(self):
        args = {"stanza": "Ripostiglio", "luminosita": 100}
        text = "accendi la luce in Ripostiglio"
        _, issues = validate_proposals(self.state, text, [(self.area.name, args)])
        self.assertFalse(issues)
        self.area.capability_domains = {"climate"}
        _, issues = validate_proposals(self.state, text, [(self.area.name, args)])
        self.assertTrue(issues)
        self.area.capability_domains = set()
        _, issues = validate_proposals(self.state, text, [(self.area.name, args)])
        self.assertTrue(issues)

    def test_area_group_overlap_includes_unexposed_members(self):
        proposals = [(self.area.name, {"stanza": "Corridoio", "luminosita": 100}),
                     (self.group.name, {"target": "Gruppo corridoio", "action": "on"})]
        _, issues = validate_proposals(self.state, "accendi Corridoio e Gruppo corridoio", proposals)
        self.assertTrue(issues)
        self.assertEqual(self.state.geometry.area_of("light.uno"), "corridoio")

    def test_selector_units_and_italian_temperature(self):
        from hass_api import selector_unit
        self.assertEqual(selector_unit("number", {"unit_of_measurement": "%"}), "percent")
        self.assertEqual(selector_unit("color_temp", {}), "kelvin")
        self.assertEqual(selector_unit("number", {"unit_of_measurement": "°C"}), "degrees")
        self.assertNotEqual(selector_unit("number", {"unit_of_measurement": "°F"}), "degrees")
        self.assertNotEqual(selector_unit("number", {"unit_of_measurement": "lux"}), "percent")
        climate = script("test_thermostat", "area", "stanza", "Corridoio",
                         {"temperatura": {"type": "number"}}, {"set": {}})
        climate.field_units = {"temperatura": "degrees"}
        climate.capability_domains = {"climate"}
        self.state.tools[climate.name] = climate
        for text, value, valid in [
            ("imposta Corridoio a 22 gradi", 22, True),
            ("imposta Corridoio a 22 °C", 23, False),
            ("imposta Corridoio al 22%", 22, False),
            ("imposta Corridoio a 22 gradi e 30%", 22, False),
        ]:
            with self.subTest(text=text):
                _, issues = validate_proposals(self.state, text, [(climate.name, {
                    "stanza": "Corridoio", "temperatura": value})])
                self.assertEqual(not issues, valid, issues)

    def test_unknown_topology_blocks_mixed_scopes(self):
        self.state.geometry.entity_areas["light.uno"] = None
        self.state.geometry.entity_areas["light.due"] = None
        proposals = [(self.area.name, {"stanza": "Corridoio", "luminosita": 100}),
                     (self.group.name, {"target": "Gruppo corridoio", "action": "on"})]
        _, issues = validate_proposals(self.state, "accendi Corridoio e Gruppo corridoio", proposals)
        self.assertTrue(issues)

    def test_configured_domains_round_trip(self):
        from overrides import save
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "config.yaml"
            path.write_text('scripts:\n  domains:\n    test_assist_regola_luminosita: [light]\n'
                            '  actions:\n    test_assist_regola_luminosita:\n'
                            '      "on": {luminosita: 100}\n      "off": {luminosita: 0}\n      set: {}\n')
            config = load(path)
            self.area.capability_domains = set()
            config.scripts.configure_actions([self.area])
            self.assertEqual(self.area.capability_domains, {"light"})
            self.assertEqual(self.area.intent_actions["on"], {"luminosita": 100})
            save(path, config)
            self.assertEqual(load(path).scripts.domains, config.scripts.domains)

    def test_floor_area_overlap_is_blocked(self):
        self.info.entities.update({key: self.info.catalog_entities[key]
                                   for key in ("light.uno", "light.due")})
        self.info.areas["corridoio"].floor_id = "piano"
        self.state.geometry = HomeGeometry.from_info(self.info)
        floor = script("floor_control", "floor", "piano", "Piano", {"action": {"type": "string"}},
                       {"on": {"action": "on"}})
        floor.name_map = {"piano": {"Piano": ["piano"]}}
        floor.capability_domains = {"light"}
        self.state.tools[floor.name] = floor
        _, issues = validate_proposals(self.state, "accendi le luci del Corridoio e del Piano", [
            (self.area.name, {"stanza": "Corridoio", "luminosita": 100}),
            (floor.name, {"piano": "Piano", "action": "on"})])
        self.assertIn("conflicting-overlap", issues)

    def test_explicit_light_rejects_thermostat_even_with_same_area_and_action(self):
        thermostat = script("test_thermostat", "area", "stanza", "Ripostiglio",
                            {"action": {"type": "string"}}, {"on": {"action": "on"}})
        self.state.tools[thermostat.name] = thermostat
        _, issues = validate_proposals(self.state, "accendi la luce in Ripostiglio", [
            (thermostat.name, {"stanza": "Ripostiglio", "action": "on"})])
        self.assertIn("tool-domain-mismatch:light", issues)
        _, issues = validate_proposals(self.state, "accendi la luce in Ripostiglio", [
            (self.area.name, {"stanza": "Ripostiglio", "luminosita": 100})])
        self.assertFalse(issues)

    def test_area_light_selector_cannot_reach_unexposed_lights(self):
        for text in ("accendi la luce in Corridoio", "accendi le luci del Corridoio"):
            _, issues = validate_proposals(self.state, text, [
                (self.area.name, {"stanza": "Corridoio", "luminosita": 100})])
            self.assertIn("target-granularity", issues)

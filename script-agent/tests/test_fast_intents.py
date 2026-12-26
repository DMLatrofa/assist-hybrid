import unittest

from action_validation import validate_proposals
from fast_intents import LightFastPath, is_light_reference
from models import Entity
from test_action_validation import state, tool
from tool_mapping import HomeGeometry


class LightFastPathTests(unittest.TestCase):
    def setUp(self):
        self.state = state()
        self.path = LightFastPath()

    def recognize(self, text, language="it", last_targets=()):
        return self.path.recognize(self.state, text, language, last_targets=last_targets)

    def assert_match(self, text, target, action, last_targets=()):
        match = self.recognize(text, last_targets=last_targets)
        self.assertIsNotNone(match, text)
        self.assertEqual(match.target, target)
        calls, issues = validate_proposals(self.state, match.text, [match.proposal])
        self.assertFalse(issues, issues)
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0].variables, {"target": target, "action": action})
        return match

    def install_phase_five_script(self):
        desk = Entity("light.esempio_studio", "Luce Studio")
        self.state.hass_info.entities[desk.entity_id] = desk
        self.state.hass_info.catalog_entities[desk.entity_id] = desk
        self.state.geometry = HomeGeometry.from_info(self.state.hass_info)
        custom = tool("assist_scrivania", {"scrivania": [desk.entity_id]})
        custom.intent_actions.pop("set")
        self.state.tools = {custom.name: custom}

    def install_corridor_group_script(self):
        corridor = tool("corridor_leds", {"Led corridoio": ["light.group"]})
        corridor.field_targets = {"target": ["light.group"]}
        corridor.intent_actions.pop("set")
        self.state.tools = {corridor.name: corridor}
        return corridor

    def test_explicit_alias_of_custom_phase_five_script(self):
        self.install_phase_five_script()
        for text in ("Accendi scrivania.", "Accendi scrivania!", "Accendi la luce scrivania"):
            with self.subTest(text=text):
                match = self.assert_match(text, "light.esempio_studio", "on")
                self.assertEqual(match.proposal[0], "assist_scrivania")
        self.assert_match("Spegni scrivania", "light.esempio_studio", "off")

    def test_stale_name_cannot_override_restricted_selector(self):
        self.install_phase_five_script()
        script = next(iter(self.state.tools.values()))
        script.field_targets["target"] = []
        text = "Accendi scrivania"
        self.assertIsNone(self.recognize(text))
        _, issues = validate_proposals(self.state, text, [
            (script.name, {"target": "scrivania", "action": "on"})])
        self.assertTrue(issues)

    def test_names_and_locations_do_not_match_prefixes(self):
        self.assert_match("Accendi la luce in Studio!", "light.studio", "on")
        self.assert_match("Spegni la luce di Studio Hobby.", "light.hobby", "off")

    def test_ambiguous_partial_complex_conditional_and_foreign_commands_abstain(self):
        for text in (
            "Accendi", "Accendi alluce di studio", "Accendi Studio Hobb", "Accendi Studio?",
            "Non accendere Studio", "Accendi e spegni Studio", "Accendi Studio e poi spegni",
            "Accendi studio e Studio Hobby", "Se esco accendi Studio", "Accendi la lampada",
            "Accendi lampada segreta", "Accendi corridoio", "Accendi Cucina", "Mettiamo 22 gradi",
            "Accendi Studio al 30%", "Accendi Studio per favore", "Come si accende la luce?",
        ):
            with self.subTest(text=text):
                self.assertIsNone(self.recognize(text))
        self.assertIsNone(self.recognize("Accendi Studio", language="en"))

    def test_explicit_group_command_validates_as_one_call_to_the_group(self):
        self.install_corridor_group_script()
        for action, text in (("on", "Accendi led corridoio"), ("off", "Spegni led corridoio!")):
            with self.subTest(action=action):
                match = self.assert_match(text, "light.group", action)
                self.assertEqual(match.proposal, (
                    "corridor_leds", {"target": "Led corridoio", "action": action},
                ))

    def test_group_requires_a_complete_explicit_command(self):
        self.install_corridor_group_script()
        for text in ("Accendi led", "Accendi corridoio", "Se esco accendi led corridoio",
                     "Accendi led corridoio e Studio", "Spegni led corridoio?", "Spegnila."):
            with self.subTest(text=text):
                self.assertIsNone(self.recognize(text, last_targets=("light.group",)))

    def test_group_requires_distinct_exposed_light_members(self):
        for members in (
            [], ["light.led1"], ["light.led1", "light.led1"],
            ["light.led1", "light.missing"], ["light.led1", "light.secret"],
            ["light.led1", "switch.relay"], ["light.led1", "light.group"],
            ["light.led1", "light.led2", None],
        ):
            with self.subTest(members=members):
                self.state = state()
                self.install_corridor_group_script()
                relay = Entity("switch.relay", "Relè")
                self.state.hass_info.entities[relay.entity_id] = relay
                self.state.hass_info.entities["light.group"].attributes["entity_id"] = members
                self.state.geometry = HomeGeometry.from_info(self.state.hass_info)
                self.assertIsNone(self.recognize("Accendi led corridoio"))

    def test_group_requires_agreement_between_registry_and_geometry(self):
        self.install_corridor_group_script()
        self.state.hass_info.catalog_entities["light.group"] = Entity(
            "light.group", "Corridoio LED", platform="group",
            attributes={"entity_id": ["light.studio", "light.led2"]},
        )
        self.assertIsNone(self.recognize("Accendi led corridoio"))
        self.state.hass_info.catalog_entities["light.group"] = self.state.hass_info.entities["light.group"]
        self.state.geometry.group_members["light.group"] = ("light.studio", "light.led2")
        self.state.configuration_revision = 1
        self.assertIsNone(self.recognize("Accendi led corridoio"))

    def test_group_requires_selector_permission_and_exact_alias(self):
        corridor = self.install_corridor_group_script()
        corridor.field_targets["target"] = ["light.led1"]
        self.assertIsNone(self.recognize("Accendi led corridoio"))
        corridor.field_targets["target"] = ["light.group", "light.led1"]
        corridor.name_map["target"]["Led corridoio"] = ["light.group", "light.led1"]
        self.state.configuration_revision = 1
        self.assertIsNone(self.recognize("Accendi led corridoio"))

    def test_group_abstains_when_another_authorized_route_can_control_it(self):
        self.install_corridor_group_script()
        alternate = tool("alternate", {"Corridoio LED": ["light.group"]})
        alternate.field_targets = {"target": ["light.group"]}
        self.state.tools[alternate.name] = alternate
        self.assertIsNone(self.recognize("Accendi led corridoio"))

    def test_group_alias_collision_with_unexposed_entity_abstains(self):
        self.install_corridor_group_script()
        hidden = Entity("light.hidden", "Led corridoio")
        self.state.hass_info.catalog_entities[hidden.entity_id] = hidden
        self.assertIsNone(self.recognize("Accendi led corridoio"))

    def test_alias_collision_across_registry_and_scripts(self):
        hidden = Entity("light.hidden", "Studio")
        self.state.hass_info.catalog_entities[hidden.entity_id] = hidden
        self.assertIsNone(self.recognize("Accendi Studio"))
        del self.state.hass_info.catalog_entities[hidden.entity_id]
        self.state.tools = {**self.state.tools, "other": tool("other", {"Studio": ["light.studio"]})}
        self.assertIsNone(self.recognize("Accendi Studio"))
        self.state.tools = {**self.state.tools, "other": tool("other", {"SoloAltro": ["light.studio"]})}
        match = self.assert_match("Accendi SoloAltro", "light.studio", "on")
        self.assertEqual(match.proposal[0], "other")
        self.assertIsNone(self.recognize("Spegnila.", last_targets=("light.studio",)))

    def test_pronoun_rechecks_ambiguity_permission_and_group_status(self):
        self.install_phase_five_script()
        self.assertTrue(is_light_reference("Spegnila."))
        self.assertIsNone(self.recognize("Spegnila."))
        self.assertIsNone(self.recognize("Spegnila.", last_targets=("light.esempio_studio", "light.studio")))
        self.assertIsNone(self.recognize("Spegnila.", last_targets=("switch.esempio_studio",)))
        self.assert_match("Spegnila.", "light.esempio_studio", "off", last_targets=("light.esempio_studio",))
        self.state.geometry.group_ids.add("light.esempio_studio")
        self.state.configuration_revision = 1
        self.assertIsNone(self.recognize("Spegnila.", last_targets=("light.esempio_studio",)))
        self.assertIsNone(self.recognize("Accendi scrivania."))
        self.state.geometry.group_ids.clear()
        self.state.tools = {}
        self.assertIsNone(self.recognize("Spegnila.", last_targets=("light.esempio_studio",)))

    def test_trusts_array_and_boolean_selectors_when_script_is_configured(self):
        candidate = self.state.tools["devices"]
        params = candidate.tool["function"]["parameters"]
        params["properties"]["target"] = {"type": "array", "items": {"type": "string"}}
        params["properties"]["turn_on"] = {"type": "boolean"}
        params["required"] = ["target", "turn_on"]
        candidate.intent_actions = {"on": {"turn_on": True}, "off": {"turn_on": False}}
        match = self.recognize("Spegni Studio")
        self.assertIsNotNone(match)
        calls, issues = validate_proposals(self.state, match.text, [match.proposal])
        self.assertFalse(issues, issues)
        self.assertEqual(calls[0].variables, {"target": ["light.studio"], "turn_on": False})

    def test_no_proposal_when_script_semantics_or_required_arguments_are_unknown(self):
        candidate = self.state.tools["devices"]
        params = candidate.tool["function"]["parameters"]
        candidate.intent_actions.clear()
        self.assertIsNone(self.recognize("Accendi Studio"))
        candidate.intent_actions["on"] = {"action": "on"}
        params["required"].append("brightness")
        self.state.configuration_revision = 1
        self.assertIsNone(self.recognize("Accendi Studio"))

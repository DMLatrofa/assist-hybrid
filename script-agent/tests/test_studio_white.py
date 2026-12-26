"""Private color preset path for the Studio bulb, including the hidden wall switch."""
import unittest
from copy import deepcopy
from types import SimpleNamespace

from action_validation import validate_proposals
from conversation import ConversationCoordinator
from models import Entity
from test_named_devices import DESK, adapter, setup_verified_lights

SCRIPT = "script_agent_bianco_studio"
REQUEST = "Luce studio bianca."


def fixture():
    state = setup_verified_lights()
    state.provider_config = SimpleNamespace(tools=SimpleNamespace(kind="gemma"))
    lamp = state.hass_info.entities[DESK]
    lamp.attributes.update(supported_color_modes=["color_temp", "hs"],
                           min_color_temp_kelvin=2000, max_color_temp_kelvin=6500)
    state.hass_info.catalog_entities[DESK] = deepcopy(lamp)
    switch = state.hass_info.catalog_entities["switch.luce_studio"]
    switch.device_id, switch.platform = "wall", "zha"
    state.hass_info.device_names["wall"] = "Luce studio"
    for key in ("switch.luce_studio_network_led", "switch.luce_studio_detach_relay",
                "switch.luce_studio_turbo_mode", "button.luce_studio_identify",
                "select.luce_studio_external_trigger_mode", "select.luce_studio_power_on_behavior",
                "binary_sensor.luce_studio_opening", "update.luce_studio_firmware"):
        state.hass_info.catalog_entities[key] = Entity(key, key, area_id="generali",
                                                       platform="zha", device_id="wall")
    tool = adapter(SCRIPT, {"scrivania": [DESK]}, [DESK])
    params = tool.tool["function"]["parameters"]
    del params["properties"]["action"]
    params["properties"]["kelvin"] = {"type": "number", "minimum": 2700, "maximum": 6500}
    params["required"] = ["kelvin", "target"]
    tool.field_units = {"kelvin": "kelvin"}
    tool.exposed = False
    tool.intent_actions = {"set": {}}
    tool.capability_domains = {"light"}
    state.tools[SCRIPT] = tool
    return state


class WhiteTests(unittest.IsolatedAsyncioTestCase):
    async def test_exact_shortcut_only_the_bulb_and_no_brightness(self):
        state = fixture()
        coord = ConversationCoordinator(state)
        for text, value in [(REQUEST, 2700), ("luce dello studio bianca calda", 2700),
                            ("Accendi la luce in studio bianca", 2700),
                            ("luce bianca nello studio", 2700), ("SCRIVANIA BIANCA!", 2700),
                            ("Metti la luce dello studio su bianco neutro", 4000),
                            ("Luce studio bianca fredda", 6500)]:
            plan = await coord.handle("same", text, "it-IT", dry_run=True)
            self.assertEqual(plan.kind, "action", (text, plan.issues))
            self.assertEqual(plan.targets, (DESK,))
            self.assertEqual([(c.tool_id, c.variables) for c in plan.calls],
                             [(SCRIPT, {"kelvin": value, "target": DESK})])
            self.assertIn(str(value), plan._command)
            self.assertNotIn("light.", plan._command)
        state.hass.call_service.assert_not_called()
        state.recognizer.get_tool_calls_with_history.assert_not_called()

    async def test_real_dispatch_mock_and_retry(self):
        state = fixture()
        state.provider_config.tools.kind = "api"
        coord = ConversationCoordinator(state)
        for _ in range(2):
            plan = await coord.handle("test", REQUEST, "it", turn_id="one")
            self.assertEqual(plan.kind, "accepted", plan.issues)
        state.hass.call_service.assert_awaited_once()
        data = state.hass.call_service.await_args.kwargs
        self.assertEqual(data["target"], {"entity_id": "script." + SCRIPT})
        self.assertEqual(data["service_data"]["variables"], {"target": DESK, "kelvin": 2700})
        self.assertEqual(data["availability"].required, (DESK,))
        state.recognizer.get_tool_calls_with_history.assert_not_called()

    async def test_new_request_after_clarification_and_existing_actions(self):
        state = fixture()
        coord = ConversationCoordinator(state)
        await coord.handle("turns", "Accendi la luce", "it", dry_run=True)
        white = await coord.handle("turns", REQUEST, "it", dry_run=True)
        self.assertEqual(white.targets, (DESK,))
        for text, target in (("Spegni studio", DESK), ("Accendi studio Hobby", "light.esempio_hobby")):
            plan = await coord.handle("turns", text, "it", dry_run=True)
            self.assertEqual(plan.targets, (target,))
            self.assertNotEqual(plan.calls[0].tool_id, SCRIPT)

    def test_denies_model_substitution_and_malformed_requests(self):
        state = fixture()
        correct = (SCRIPT, {"target": "scrivania", "kelvin": 2700})
        for phrase in ("Luce studio Hobby bianca", "non mettere la luce studio bianca",
                       "Luce studio bianca?", "Luce studio bianca e bagno", "Luce studio bianca 50%",
                       "Spegni la luce studio bianca", "Luce studio bianca calda fredda",
                       "imposta scrivania a 2700 kelvin", "Accendi scrivania", "studio", "Luce bianca"):
            self.assertTrue(validate_proposals(state, phrase, [correct])[1], phrase)
        for other in ({"kelvin": k, "target": "scrivania"} for k in (2700.0, True, 4000, 6500, 2800)):
            self.assertTrue(validate_proposals(state, REQUEST, [(SCRIPT, other)])[1])
        for calls in ([correct, correct], [(SCRIPT, {"target": "esempio_hobby", "kelvin": 2700})],
                      [("assist_scrivania", {"target": "scrivania", "action": "on"})]):
            self.assertTrue(validate_proposals(state, REQUEST, calls)[1])

    async def test_missing_authority_conflict_and_incompatible_lamp(self):
        for fault in ("script", "unexposed", "moved", "unsupported", "range", "multiple", "visible_switch",
                      "collision", "alias", "schema", "units", "group", "extra_switch",
                      "unrelated_sensor", "visible_setting"):
            s = fixture()
            info = s.hass_info
            lamp = info.entities[DESK]
            tool = s.tools[SCRIPT]
            if fault == "script":
                del s.tools[SCRIPT]
            elif fault == "unexposed":
                del info.entities[DESK]
            elif fault == "moved":
                lamp.area_id = "studio_hobby"
            elif fault == "unsupported":
                lamp.attributes["supported_color_modes"] = ["hs"]
            elif fault == "range":
                lamp.attributes["min_color_temp_kelvin"] = 3000
            elif fault == "multiple":
                tool.field_targets["target"].append("light.esempio_hobby")
            elif fault == "visible_switch":
                info.entities["switch.luce_studio"] = info.catalog_entities["switch.luce_studio"]
            elif fault == "extra_switch":
                info.catalog_entities["switch.extra"] = Entity("switch.extra", "Extra", area_id="generali",
                                                                platform="zha", device_id="wall")
            elif fault == "unrelated_sensor":
                key = "binary_sensor.luce_studio_opening"
                info.catalog_entities[key].device_id = "other"
                info.catalog_entities[key].name = "Luce studio"
            elif fault == "visible_setting":
                key = "switch.luce_studio_network_led"
                info.entities[key] = info.catalog_entities[key]
            elif fault == "collision":
                info.catalog_entities["light.b"] = Entity("light.b", "Luce studio bianca")
            elif fault == "alias":
                s.overrides.names.by_kind["entity"][DESK] = ["altra"]
            elif fault == "schema":
                tool.tool["function"]["parameters"]["properties"]["brightness"] = {"type": "number"}
            elif fault == "units":
                tool.field_units["kelvin"] = "degrees"
            else:
                lamp.platform = "group"
            plan = await ConversationCoordinator(s).handle("bad", REQUEST, "it")
            self.assertNotIn(plan.kind, ("accepted", "action"), fault)
            s.hass.call_service.assert_not_called()
            s.recognizer.get_tool_calls_with_history.assert_not_called()

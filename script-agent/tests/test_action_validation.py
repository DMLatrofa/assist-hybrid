import unittest
from types import SimpleNamespace

from hass_api import HomeAssistantInfo, SatelliteInfo, Tool
from models import Area, Entity, Floor
from tool_mapping import HomeGeometry
from action_validation import (
    clarification_base, compatible_correction, merge_clarification,
    qualified_clarification_target, repair_clarification_base, validate_proposals,
)


def tool(name, names, kind="entity", extra=None):
    properties = {"target": {"type": "string"}, "action": {
        "type": "string", "enum": ["on", "off"]},
        "brightness": {"type": "integer", "minimum": 1, "maximum": 100},
        "color_temperature": {"type": "integer", "minimum": 2000, "maximum": 6500}}
    if extra:
        properties.update(extra)
    return Tool(name=name, tool={"type": "function", "function": {"name": name,
        "parameters": {"type": "object", "properties": properties,
                       "required": ["target", "action"]}}},
        name_map={"target": names}, field_kinds={"target": kind}, capability_domains={"light"},
        intent_actions={"on": {"action": "on"}, "off": {"action": "off"},
                        "set": {"action": "on"}})


def state():
    entities = {
        "light.studio": Entity("light.studio", "Studio"),
        "light.hobby": Entity("light.hobby", "Studio Hobby"),
        "light.group": Entity("light.group", "Corridoio LED",
            attributes={"entity_id": ["light.led1", "light.led2"]}, platform="group"),
        "light.led1": Entity("light.led1", "LED uno"),
        "light.led2": Entity("light.led2", "LED due"),
        "light.k1": Entity("light.k1", "Lampada", area_id="kitchen"),
        "light.k2": Entity("light.k2", "Lampada", area_id="office"),
    }
    hidden = {"light.secret": Entity("light.secret", "Lampada segreta")}
    info = HomeAssistantInfo(states={}, entities=entities,
        areas={"kitchen": Area("kitchen", "Cucina"), "office": Area("office", "Ufficio")},
        floors={}, catalog_entities={**entities, **hidden})
    names = {e.name: [e.entity_id] for e in entities.values()}
    names["Lampada"] = ["light.k1", "light.k2"]
    return SimpleNamespace(hass_info=info, geometry=HomeGeometry.from_info(info),
        tools={"devices": tool("devices", names),
               "areas": tool("areas", {"Cucina": ["kitchen"], "Ufficio": ["office"]}, "area")})


def climate_state():
    entities = {
        "climate.vsm": Entity("climate.vsm", "VSM", area_id="studio"),
        "climate.hobby": Entity("climate.hobby", "VSH", area_id="studio_hobby"),
    }
    info = HomeAssistantInfo(states={}, entities=entities, catalog_entities=entities.copy(),
        areas={"studio": Area("studio", "Studio"),
               "studio_hobby": Area("studio_hobby", "Studio Hobby")}, floors={})
    temperature = Tool(name="temperature", tool={"type": "function", "function": {
        "name": "temperature", "parameters": {"type": "object", "properties": {
            "stanza": {"type": "string"}, "temperatura": {"type": "integer"}},
            "required": ["stanza", "temperatura"]}}},
        name_map={"stanza": {"Studio": ["studio"], "Studio Hobby": ["studio_hobby"]}},
        field_kinds={"stanza": "area"}, capability_domains={"climate"},
        field_units={"temperatura": "degrees"}, intent_actions={"set": {}})
    return SimpleNamespace(hass_info=info, geometry=HomeGeometry.from_info(info),
                           tools={temperature.name: temperature})


class ValidationTests(unittest.TestCase):
    def setUp(self):
        self.state = state()

    def check(self, text, proposals, satellite=None):
        return validate_proposals(self.state, text, proposals, satellite)

    def test_clarification_reconstructs_natural_word_order(self):
        self.assertEqual(merge_clarification("imposta 22 gradi", "la valvola dello studio"),
                         "imposta la valvola dello studio a 22 gradi")
        self.assertEqual(merge_clarification("imposta 22 gradi", "il termosifone dello studio a 22 gradi"),
                         "imposta il termosifone dello studio a 22 gradi")
        self.assertEqual(merge_clarification("accendi", "lo studio"), "accendi lo studio")
        self.assertEqual(merge_clarification("imposta trenta per cento", "lo studio"),
                         "imposta trenta per cento lo studio")

    def test_climate_device_in_named_room(self):
        current = climate_state()
        proposal = [("temperature", {"stanza": "Studio", "temperatura": 22})]
        for text in ("Imposta la valvola dello studio a 22 gradi",
                     "Imposta a temperatura dalla valvola dello studio e 22 gradi.",
                     "Imposta il termosifone dello studio a 22 gradi"):
            with self.subTest(text=text):
                _, issues = validate_proposals(current, text, proposal)
                self.assertFalse(issues, issues)
        for text in ("Imposta la vola dello studio a 22 gradi",
                     "Imposta la valvola dello Studio Hobby a 22 gradi",
                     "Imposta la valvola dello studio a 23 gradi"):
            with self.subTest(text=text):
                self.assertTrue(validate_proposals(current, text, proposal)[1])
        current.geometry.entity_areas["climate.second"] = "studio"
        self.assertIn("target-granularity", validate_proposals(current,
            "Imposta la valvola dello studio a 22 gradi", proposal)[1])
        del current.geometry.entity_areas["climate.second"]
        current.geometry.entity_areas["climate.vsm"] = None
        self.assertIn("target-granularity", validate_proposals(current,
            "Imposta la valvola dello studio a 22 gradi", proposal)[1])

    def test_signed_temperatures_keep_the_sign_when_validated(self):
        current = climate_state()
        for value in ("-22", "−22", "- 22", "meno ventidue"):
            text = f"Mettiamo Studio a {value} gradi"
            with self.subTest(text=text):
                negative = [("temperature", {"stanza": "Studio", "temperatura": -22})]
                positive = [("temperature", {"stanza": "Studio", "temperatura": 22})]
                self.assertFalse(validate_proposals(current, text, negative)[1])
                self.assertTrue(validate_proposals(current, text, positive)[1])
                self.assertEqual(clarification_base(text), f"imposta {value} gradi")
        for text in (
            "imposta Studio a -,22 gradi", "imposta Studio a ,22 gradi",
            "imposta Studio - a 22 gradi", "imposta Studio a 20 o 22 gradi",
            "imposta Studio a 22 gradi Fahrenheit", "imposta Studio a 22 °F",
            "imposta Studio a 22 gradi Kelvin", "imposta Studio a 22 gradi e Kelvin",
            "Evita di impostare Studio a 22 gradi", "se esci imposta Studio a 22 gradi",
        ):
            with self.subTest(text=text):
                self.assertTrue(validate_proposals(current, text, positive)[1])
                self.assertFalse(compatible_correction(current, "imposta Studio a 22 gradi", text))
        self.assertFalse(validate_proposals(current, "mettiamo Studio a +22 gradi", positive)[1])

    def test_leading_decimal_and_unsupported_percent_are_not_light_levels(self):
        proposal = [("devices", {"target": "Studio", "action": "on", "brightness": 30})]
        for text in ("metti Studio a ,30%", "metti Studio a -,30%", "metti Studio a -30%",
                     "metti Studio a 20 o 30%", "metti Studio al 30% kelvin"):
            with self.subTest(text=text):
                self.assertTrue(self.check(text, proposal)[1])

    def test_qualified_fragments_keep_climate_granularity_across_corrections(self):
        current = climate_state()
        self.assertTrue(qualified_clarification_target(current, "la valvola"))
        self.assertTrue(qualified_clarification_target(current, "22 gradi"))
        self.assertTrue(qualified_clarification_target(current, "la valvola dello Studio"))
        self.assertFalse(qualified_clarification_target(current, "la valvola oppure il gatto"))
        self.assertFalse(compatible_correction(
            current, "Imposta le valvole dello Studio", "la valvola a 22 gradi"))
        self.assertFalse(compatible_correction(
            current, "Imposta la valvola dello Studio", "le valvole a 22 gradi"))
        self.assertTrue(compatible_correction(
            current, "Imposta le valvole dello Studio", "22 gradi"))

    def test_singular_climate_requests_cannot_target_a_group_or_floor(self):
        current = climate_state()
        current.hass_info.floors["first"] = Floor("first", "Primo piano")
        current.geometry.group_ids.add("climate.studio_group")
        temperature = current.tools["temperature"]
        temperature.name_map["stanza"].update({
            "Primo piano": ["first"], "Termosifone studio": ["climate.studio_group"],
        })
        for alias in ("Primo piano", "Termosifone studio"):
            text = f"imposta la valvola sul {alias} a 22 gradi"
            proposals = [("temperature", {"stanza": alias, "temperatura": 22})]
            with self.subTest(text=text):
                self.assertIn("target-granularity", validate_proposals(current, text, proposals)[1])

    def test_repair_base_requires_a_single_garbled_nominal_target(self):
        self.assertEqual(repair_clarification_base(
            climate_state(), "Imposta la temperatura della vola a 22 gradi"), "imposta 22 gradi")
        self.assertEqual(repair_clarification_base(self.state, "Accendi alluce di studio"), "accendi")
        for text in (
            "Accendi alluce distrattamente di studio", "Accendi gruppo di Corridoio LED",
            "Evita di accendere Studio", "Accendi Studio senza accendere cucina",
        ):
            with self.subTest(text=text):
                self.assertIsNone(repair_clarification_base(self.state, text))

    def test_alias_must_be_authorized_by_the_proposed_tool_and_field(self):
        current = self.state.tools["devices"]
        other = tool("other", {"SoloAltro": ["light.studio"]})
        self.state.tools[other.name] = other
        self.assertIn("alias-not-allowed:target", self.check(
            "Accendi SoloAltro", [("devices", {"target": "Studio", "action": "on"})])[1])
        self.assertFalse(self.check(
            "Accendi SoloAltro", [("other", {"target": "SoloAltro", "action": "on"})])[1])

        schema = current.tool["function"]["parameters"]["properties"]
        schema["second_target"] = {"type": "string"}
        current.name_map["second_target"] = {"AltroCampo": ["light.studio"]}
        current.field_kinds["second_target"] = "entity"
        self.assertIn("alias-not-allowed:target", self.check(
            "Accendi AltroCampo", [("devices", {"target": "Studio", "action": "on"})])[1])
        current.name_map["target"] = {}
        self.assertIn("unresolved:target", self.check(
            "Accendi AltroCampo", [("devices", {"target": "light.studio", "action": "on"})])[1])

    def test_scoped_name_does_not_hide_a_registry_collision(self):
        shadow = Entity("light.shadow", "Studio")
        self.state.hass_info.entities[shadow.entity_id] = shadow
        self.state.tools["other"] = tool("other", {"Seconda luce": [shadow.entity_id]})
        self.assertIn("ambiguous-target", self.check(
            "Accendi Studio", [("devices", {"target": "Studio", "action": "on"})])[1])

    def test_longest_word_boundary_and_wrong_model_target(self):
        calls, issues = self.check("accendi Studio", [("devices", {"target": "Studio", "action": "on"})])
        self.assertFalse(issues)
        self.assertEqual(calls[0].variables["target"], "light.studio")
        for text, target in [("accendi Studio", "Studio Hobby"),
                             ("accendi Studio Hobby", "Studio"),
                             ("accendi alluce di studio", "Studio"),
                             ("accendi allucestudio", "Studio")]:
            with self.subTest(text=text):
                self.assertTrue(self.check(text, [("devices", {"target": target, "action": "on"})])[1])

    def test_percentage_action_and_temperature_mismatch(self):
        valid = [("devices", {"target": "Studio", "action": "on", "brightness": 30})]
        self.assertFalse(self.check("metti studio al trenta per cento", valid)[1])
        for args in [
            {"target": "Studio", "action": "off", "brightness": 30},
            {"target": "Studio", "action": "on", "color_temperature": 3000},
            {"target": "Studio", "action": "on", "brightness": 40},
        ]:
            with self.subTest(args=args):
                self.assertTrue(self.check("metti studio al 30%", [("devices", args)])[1])
        self.assertTrue(self.check("metti alluce di studio al trenta per cento", valid)[1])
        self.assertTrue(self.check("spegni studio", valid)[1])

    def test_collision_context_hidden_and_granularity(self):
        proposal = [("devices", {"target": "Lampada", "action": "on"})]
        self.assertTrue(self.check("accendi lampada", proposal)[1])
        calls, issues = self.check("accendi lampada", proposal, SatelliteInfo(area_id="office"))
        self.assertFalse(issues)
        self.assertEqual(calls[0].variables["target"], "light.k2")
        self.assertTrue(self.check("accendi lampada segreta", proposal)[1])
        self.assertTrue(self.check("accendi Studio", [("areas", {"target": "Cucina", "action": "on"})])[1])
        self.assertTrue(self.check("accendi Studio", [("missing", {})])[1])

    def test_spoken_room_overrides_satellite_and_conflicts_are_blocked(self):
        proposal = [("devices", {"target": "Lampada", "action": "on"})]
        calls, issues = self.check("accendi lampada in ufficio", proposal,
                                   SatelliteInfo(area_id="kitchen"))
        self.assertFalse(issues)
        self.assertEqual(calls[0].variables["target"], "light.k2")
        self.assertTrue(self.check("accendi Studio in cucina", [
            ("devices", {"target": "Studio", "action": "on"})])[1])

    def test_negation_wrong_domain_and_unrequested_parameters(self):
        proposal = [("devices", {"target": "Studio", "action": "on"})]
        for text in ("non accendere Studio", "forse accendi Studio", "accendi Studio?"):
            self.assertTrue(self.check(text, proposal)[1])
        self.assertTrue(self.check("accendi Studio", [("devices", {
            "target": "Studio", "action": "on", "brightness": 30})])[1])
        self.state.tools["devices"].friendly_name = "Lights on/off"
        self.state.tools["devices"].name_map["target"]["Switch"] = ["switch.test"]
        self.assertTrue(self.check("accendi Switch", [
            ("devices", {"target": "Switch", "action": "on"})])[1])

    def test_explicit_device_name_and_area_granularity(self):
        self.state.hass_info.entities["light.studio"].device_id = "device-1"
        self.state.hass_info.device_names["device-1"] = "Scrivania"
        calls, issues = self.check("accendi Scrivania", [
            ("devices", {"target": "Studio", "action": "on"})])
        self.assertFalse(issues)
        self.assertEqual(calls[0].variables["target"], "light.studio")
        self.assertTrue(self.check("accendi lampada di cucina", [
            ("areas", {"target": "Cucina", "action": "on"})])[1])

    def test_conflicting_scripts_and_partial_group_overlap_are_blocked(self):
        self.state.tools["other"] = tool("other", self.state.tools["devices"].name_map["target"])
        self.assertTrue(self.check("accendi Studio", [
            ("devices", {"target": "Studio", "action": "on"}),
            ("other", {"target": "Studio", "action": "on"})])[1])
        self.state.geometry.group_members["light.other_group"] = ("light.led2", "light.studio")
        self.state.tools["devices"].name_map["target"]["Altro gruppo"] = ["light.other_group"]
        self.assertTrue(self.check("accendi Corridoio LED e Altro gruppo", [
            ("devices", {"target": "Corridoio LED", "action": "on"}),
            ("devices", {"target": "Altro gruppo", "action": "on"})])[1])

    def test_unrelated_script_with_action_field_is_not_an_authority(self):
        candidate = self.state.tools["devices"]
        candidate.intent_actions = {}
        candidate.name = "delete_light_on_off"
        self.state.tools = {"delete_light_on_off": candidate}
        self.assertTrue(self.check("accendi Studio", [
            ("delete_light_on_off", {"target": "Studio", "action": "on"})])[1])

    def test_missing_unit_and_degree_kelvin_confusion(self):
        for text, args in [
            ("metti Studio a 30", {"target": "Studio", "action": "on"}),
            ("metti Studio a 22 gradi", {"target": "Studio", "action": "on",
                                         "color_temperature": 2200}),
            ("metti Studio al 30%", {"target": "Studio", "action": "on",
                                     "color_temperature": 3000}),
        ]:
            with self.subTest(text=text):
                self.assertTrue(self.check(text, [("devices", args)])[1])
        self.assertFalse(self.check("metti Studio a 3000 kelvin", [
            ("devices", {"target": "Studio", "action": "on",
                         "color_temperature": 3000})])[1])

    def test_named_script_cannot_bypass_negation(self):
        self.state.tools["devices"].friendly_name = "Notify Mike"
        self.assertTrue(self.check("non Notify Mike Studio", [
            ("devices", {"target": "Studio", "action": "on"})])[1])

    def test_standard_blueprint_signatures_and_explicit_configuration(self):
        candidate = self.state.tools["devices"]
        candidate.name = "device_on_off"
        candidate.intent_actions = {}
        self.state.tools = {"device_on_off": candidate}
        self.assertFalse(self.check("accendi Studio", [
            ("device_on_off", {"target": "Studio", "action": "on"})])[1])
        candidate.name = "custom_script"
        self.state.tools = {"custom_script": candidate}
        self.assertTrue(self.check("accendi Studio", [
            ("custom_script", {"target": "Studio", "action": "on"})])[1])
        candidate.intent_actions = {"on": {"action": "on"}}
        self.assertFalse(self.check("accendi Studio", [
            ("custom_script", {"target": "Studio", "action": "on"})])[1])

    def test_legacy_area_blueprint_and_explicit_entity_blueprint(self):
        area = Tool(name="multiple_area_lights", tool={"type": "function", "function": {
            "name": "multiple_area_lights", "parameters": {"type": "object",
                "properties": {"areas": {"type": "array", "items": {"type": "string"}},
                               "turn_on": {"type": "boolean"},
                               "brightness": {"type": "integer", "minimum": 1, "maximum": 100}},
                "required": ["areas", "turn_on"]}}},
            name_map={"areas": {"Cucina": ["kitchen"]}}, field_kinds={"areas": "area"})
        entity = Tool(name="device_on_off", tool={"type": "function", "function": {
            "name": "device_on_off", "parameters": {"type": "object",
                "properties": {"device_name": {"type": "string"}, "action": {
                    "type": "string", "enum": ["on", "off"]}},
                "required": ["device_name", "action"]}}},
            name_map={"device_name": {"Studio": ["light.studio"]}},
            field_kinds={"device_name": "entity"})
        self.state.tools = {area.name: area, entity.name: entity}
        calls, issues = self.check("metti cucina al 30%", [(area.name, {
            "areas": ["Cucina"], "turn_on": True, "brightness": 30})])
        self.assertFalse(issues)
        self.assertEqual(calls[0].variables["areas"], ["kitchen"])
        calls, issues = self.check("accendi Studio", [(entity.name, {
            "device_name": "Studio", "action": "on"})])
        self.assertFalse(issues)
        self.assertEqual(calls[0].variables["device_name"], "light.studio")
        self.assertTrue(self.check("accendi Studio", [(area.name, {
            "areas": ["Cucina"], "turn_on": True})])[1])

    def test_floor_alias_and_override_do_not_grant_control(self):
        from models import Floor
        self.state.hass_info.floors["first"] = Floor("first", "Primo piano", ["Sopra"])
        floor = tool("floor", {"Sopra": ["first"]}, "floor")
        self.state.tools["floor"] = floor
        calls, issues = self.check("accendi Sopra", [
            ("floor", {"target": "Sopra", "action": "on"})])
        self.assertFalse(issues)
        self.assertEqual(calls[0].variables["target"], "first")
        self.assertTrue(self.check("accendi Sopra", [
            ("devices", {"target": "Studio", "action": "on"})])[1])

    def test_group_and_member_overlap_is_sent_once(self):
        proposals = [("devices", {"target": "Corridoio LED", "action": "on"}),
                     ("devices", {"target": "LED uno", "action": "on"})]
        calls, issues = self.check("accendi Corridoio LED e LED uno", proposals)
        self.assertFalse(issues)
        self.assertEqual([c.variables["target"] for c in calls], ["light.group"])
        calls, issues = self.check("accendi Studio", [
            ("devices", {"target": "Studio", "action": "on"}),
            ("devices", {"target": "Studio", "action": "on"})])
        self.assertFalse(issues)
        self.assertEqual(len(calls), 1)

class ValidationFlowTests(unittest.IsolatedAsyncioTestCase):
    async def test_qualified_temperature_clarification_preserves_action(self):
        from concurrent.futures import ThreadPoolExecutor
        from unittest.mock import AsyncMock
        from conversation import ConversationCoordinator
        current = climate_state()
        current.hass = SimpleNamespace(call_service=AsyncMock())
        requests = []
        def recognize(text, language, history):
            requests.append((text, history))
            return [("temperature", {"stanza": "Studio", "temperatura": 22})], ""
        current.recognizer = SimpleNamespace(get_tool_calls_with_history=recognize)
        with ThreadPoolExecutor(max_workers=1) as executor:
            current.llama_executor = executor
            coordinator = ConversationCoordinator(current)
            for session, answer in (("a", "la valvola dello studio"),
                                    ("b", "il termosifone dello studio a 22 gradi")):
                first = await coordinator.handle(session,
                    "Imposta la temperatura della vola a 22 gradi", "it")
                self.assertEqual(first.kind, "clarify")
                result = await coordinator.handle(session, answer, "it")
                self.assertEqual(result.kind, "accepted", result.issues)
                self.assertFalse(any(turn["kind"] == "clarify" for turn in requests[-1][1]))
                self.assertEqual(coordinator.store.get(session).history[0].kind, "clarify")
            self.assertEqual(current.hass.call_service.await_count, 2)
            await coordinator.handle("c", "Imposta la temperatura della vola a 22 gradi", "it")
            result = await coordinator.handle("c", "il gatto dello studio", "it")
            self.assertNotEqual(result.kind, "accepted")
            self.assertEqual(current.hass.call_service.await_count, 2)

    async def test_typo_clarification_then_single_dispatch(self):
        import asyncio
        from concurrent.futures import ThreadPoolExecutor
        from unittest.mock import AsyncMock
        from conversation import ConversationCoordinator
        current = state()
        current.hass = SimpleNamespace(call_service=AsyncMock())
        requests = []
        def recognize(text, language, history):
            requests.append((text, history))
            return [("devices", {"target": "Studio", "action": "on"})], ""
        current.recognizer = SimpleNamespace(get_tool_calls_with_history=recognize)
        with ThreadPoolExecutor(max_workers=1) as executor:
            current.llama_executor = executor
            coordinator = ConversationCoordinator(current)
            async def heartbeat():
                while True:
                    await asyncio.sleep(0.001)
            pulse = asyncio.create_task(heartbeat())
            try:
                first = await coordinator.handle("a", "accendi alluce di studio", "it")
                self.assertEqual(first.kind, "clarify")
                current.hass.call_service.assert_not_called()
                second = await coordinator.handle("a", "lo studio", "it")
                self.assertEqual(second.kind, "accepted")
                self.assertEqual(requests[-1][1][-1]["kind"], "clarify")
                current.hass.call_service.assert_awaited_once()
                await coordinator.handle("b", "accendi alluce di studio", "it")
                await coordinator.handle("b", "annulla", "it")
                await coordinator.handle("b", "lo studio", "it")
                current.hass.call_service.assert_awaited_once()
            finally:
                pulse.cancel()
                try:
                    await pulse
                except asyncio.CancelledError:
                    pass


if __name__ == "__main__":
    unittest.main()

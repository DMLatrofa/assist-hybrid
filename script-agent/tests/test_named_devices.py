import unittest
from copy import deepcopy

from action_validation import validate_proposals
from conversation import ConversationCoordinator
from fast_intents import LightFastPath
from hass_api import Tool
from models import Area, Entity
from named_devices import restrict_device_tool
from test_named_light_area import AREA, outdoor


LIGHTS = "script_agent_luci_singole"
FAN = "script_agent_ventola_bagno"
VERANDA = "light.veranda_principale"
CORRIDOR = "light.led_corridoio"
MEMBERS = ["light.corridoio_a", "light.corridoio_b"]
FAN_ID = "switch.ventola_bagno"
DESK = "light.esempio_studio"
SALONE = "light.salone_principale"
KITCHEN = "light.cucina_principale"


def adapter(name, labels, targets):
    return restrict_device_tool(Tool(
        name=name,
        tool={"type": "function", "function": {"name": name, "parameters": {
            "type": "object",
            "properties": {
                "target": {"type": "string", "enum": list(labels)},
                "action": {"type": "string", "enum": ["on", "off"]},
            },
            "required": ["target", "action"],
        }}},
        exposed=True,
        name_map={"target": labels},
        field_kinds={"target": "entity"},
        field_targets={"target": targets},
    ))


def setup_devices():
    state, _ = outdoor()
    info = state.hass_info
    info.areas.update({"cucina": Area("cucina", "Cucina"), "bagno": Area("bagno", "Bagno")})
    info.device_names["veranda"] = "Luce veranda"
    info.entities.update({
        VERANDA: Entity(VERANDA, "Luce veranda", area_id="cucina", device_id="veranda", platform="switch_as_x"),
        FAN_ID: Entity(FAN_ID, "Ventola bagno", area_id="bagno"),
        CORRIDOR: Entity(CORRIDOR, "LED corridoio", {"entity_id": MEMBERS},
                         area_id="corridoio", platform="group"),
        DESK: Entity(DESK, "Scrivania", area_id="studio"),
    })
    for member in MEMBERS:
        info.entities[member] = Entity(member, member, area_id="corridoio")
    info.catalog_entities.update({
        **deepcopy(info.entities),
        "switch.veranda_relay": Entity("switch.veranda_relay", "Relay", area_id="cucina", device_id="veranda"),
        "sensor.veranda_diagnostic": Entity(
            "sensor.veranda_diagnostic", "Battery", area_id="cucina", device_id="veranda",
        ),
    })
    lights = adapter(LIGHTS, {"Luce veranda": [VERANDA], "LED corridoio": [CORRIDOR], "Scrivania": [DESK]},
                     [VERANDA, CORRIDOR, DESK])
    fan = adapter(FAN, {"Ventola bagno": [FAN_ID]}, [FAN_ID])
    desk = adapter("legacy_desk_toggle", {"Scrivania": [DESK]}, [DESK])
    desk.intent_actions = {"on": {"action": "on"}, "off": {"action": "off"}}
    desk.capability_domains = {"light"}
    state.tools.update({LIGHTS: lights, FAN: fan, desk.name: desk})
    state.set_home_info(info)
    return state


def setup_room_lights():
    state = setup_devices()
    info = state.hass_info
    info.areas["soggiorno"] = Area("soggiorno", "Soggiorno")
    area = state.tools["regola_luminosita"]
    for room, label in (("soggiorno", "Soggiorno"), ("cucina", "Cucina")):
        area.name_map["stanza"][label] = [room]
        area.field_targets["stanza"].append(room)
        area.tool["function"]["parameters"]["properties"]["stanza"]["enum"].append(label)
    labels = {"Luce veranda": [VERANDA]}
    for target, label, room in ((SALONE, "Luce salone", "soggiorno"),
                                ("light.luce_salone", "Luce piantana", "soggiorno"),
                                (KITCHEN, "Luce cucina", "cucina")):
        labels[label] = [target]
        info.entities[target] = Entity(target, label, area_id=room, platform="switch_as_x", device_id=label)
        info.catalog_entities[target] = deepcopy(info.entities[target])
    state.tools[LIGHTS] = adapter(LIGHTS, labels, [VERANDA, SALONE, "light.luce_salone", KITCHEN])
    state.set_home_info(info)
    return state


def setup_verified_lights():
    state = setup_room_lights()
    info = state.hass_info
    info.areas["camera_da_letto"] = Area("camera_da_letto", "Camera da letto")
    labels = dict(state.tools[LIGHTS].name_map["target"])
    for target, label, room in (("light.camera_principale", "Luce camera da letto", "camera_da_letto"),
                                ("light.bagno_principale", "Luce bagno", "bagno"),
                                ("light.esempio_hobby", "esempio_hobby", "studio_hobby")):
        labels[label] = [target]
        info.entities[target] = Entity(target, label, area_id=room)
        info.catalog_entities[target] = deepcopy(info.entities[target])
    state.tools[LIGHTS] = adapter(LIGHTS, labels, [v[0] for v in labels.values()])
    info.entities[DESK].name = "esempio_studio"
    info.catalog_entities[DESK].name = "esempio_studio"
    info.catalog_entities["switch.luce_studio"] = Entity("switch.luce_studio", "Luce studio", area_id="generali")
    state.overrides.names.by_kind["entity"][DESK] = ["scrivania"]
    del state.tools["legacy_desk_toggle"]
    desk = adapter("assist_scrivania", {"scrivania": [DESK]}, [DESK])
    desk.intent_actions = {"on": {"action": "on"}, "off": {"action": "off"}}
    desk.capability_domains = {"light"}
    state.tools[desk.name] = desk
    state.set_home_info(info)
    return state


class VerifiedRoomTests(unittest.IsolatedAsyncioTestCase):
    async def test_studio_shortcuts_share_the_bulb_when_wall_device_is_hidden(self):
        from test_studio_white import fixture
        state = fixture()
        agent = ConversationCoordinator(state)
        for text, action in (
            ("Spegni luce studio", "off"), ("Spegni studio", "off"),
            ("Accendi la luce studio!", "on"), ("Spegni la luce dello studio.", "off"),
        ):
            with self.subTest(text=text):
                plan = await agent.handle("phone", text, "it", dry_run=True)
                self.assertEqual(plan.kind, "action", plan.issues)
                self.assertEqual(plan.targets, (DESK,))
                self.assertEqual([(c.tool_id, c.variables) for c in plan.calls],
                                 [("assist_scrivania", {"target": DESK, "action": action})])
        state.recognizer.get_tool_calls_with_history.assert_not_called()
        state.hass.call_service.assert_not_called()

    def test_studio_wall_exception_does_not_hide_other_collisions(self):
        from test_studio_white import fixture
        for reason in ("exposed", "moved", "unknown", "different", "other", "alias", "room"):
            state = fixture()
            info = state.hass_info
            switch = info.catalog_entities["switch.luce_studio"]
            if reason == "exposed":
                info.entities[switch.entity_id] = switch
            elif reason == "moved":
                switch.area_id = "studio"
            elif reason == "unknown":
                switch.platform = "unknown"
            elif reason == "different":
                sensor = info.catalog_entities["binary_sensor.luce_studio_opening"]
                sensor.name, sensor.device_id = "Luce studio", "unrelated"
            elif reason == "other":
                info.catalog_entities["light.other"] = Entity("light.other", "Luce studio")
            elif reason == "alias":
                info.catalog_entities["light.other"] = Entity("light.other", "La luce studio")
            else:
                info.catalog_entities["light.other"] = Entity("light.other", "Studio")
            state.set_home_info(info)
            with self.subTest(reason=reason):
                text = "Spegni la luce studio"
                self.assertIsNone(LightFastPath().recognize(state, text, "it"))
                proposal = ("assist_scrivania", {"target": "scrivania", "action": "off"})
                self.assertFalse(validate_proposals(state, text, [proposal])[0])

    async def test_short_commands_in_one_session_never_expand_to_the_whole_area(self):
        state = setup_verified_lights()
        state.hass_info.catalog_entities["light.display_studio"] = Entity(
            "light.display_studio", "Display orologio", area_id="studio")
        state.set_home_info(state.hass_info)
        agent = ConversationCoordinator(state)
        for target, phrases in (
            (SALONE, ("salone", "il salone", "soggiorno", "il soggiorno", "la luce del salone",
                      "la luce in salone", "la luce in soggiorno", "la luce nel soggiorno")),
            (KITCHEN, ("cucina", "la cucina", "la luce della cucina", "la luce in cucina",
                       "la lampada nella cucina")),
            ("light.camera_principale",
             ("camera", "la camera", "camera da letto", "la camera da letto", "la luce della camera")),
            ("light.bagno_principale", ("bagno", "il bagno", "la luce del bagno")),
            (VERANDA, ("veranda", "la veranda")),
            ("light.luce_salone", ("piantana", "la piantana")),
            (DESK, ("studio", "lo studio", "la luce dello studio", "la luce nello studio", "la luce in studio")),
            ("light.esempio_hobby", ("studio Hobby", "lo studio Hobby", "la luce dello studio Hobby",
                            "la luce nello studio Hobby", "studio Obby", "lo studio Obby",
                            "la luce dello studio Obby", "la luce nello studio Obby")),
        ):
            for name in phrases:
                for verb, action in (("Accendi", "on"), ("Spegni", "off")):
                    with self.subTest(verb=verb, name=name):
                        plan = await agent.handle("phone", f"{verb} {name}.", "it", dry_run=True)
                        self.assertEqual(plan.kind, "action", plan.issues)
                        self.assertEqual(plan.targets, (target,))
                        tool = "assist_scrivania" if target == DESK else LIGHTS
                        self.assertEqual([(c.tool_id, c.variables) for c in plan.calls],
                                         [(tool, {"target": target, "action": action})])
        state.recognizer.get_tool_calls_with_history.assert_not_called()
        state.hass.call_service.assert_not_called()

    def test_short_name_does_not_override_collision_or_script_change(self):
        for case in ("missing", "collision", "ineligible", "conflict", "relocated", "ambiguous"):
            state = setup_verified_lights()
            info = state.hass_info
            desk = state.tools["assist_scrivania"]
            if case == "missing":
                del info.entities[DESK]
            elif case == "collision":
                info.catalog_entities["light.other"] = Entity("light.other", "Studio")
            elif case == "ineligible":
                desk.field_targets["target"] = []
            elif case == "conflict":
                desk.name_map["target"]["scrivania"] = ["light.esempio_hobby"]
            elif case == "relocated":
                info.entities[DESK].area_id = "studio_hobby"
            else:
                desk.name_map["target"]["scrivania"].append("light.esempio_hobby")
            state.set_home_info(info)
            with self.subTest(case=case):
                phrase = "Accendi lo studio"
                self.assertIsNone(LightFastPath().recognize(state, phrase, "it"))
                for candidate in (("regola_luminosita", {"stanza": "Studio", "luminosita": 100}),
                                  (LIGHTS, {"target": "esempio_hobby", "action": "on"}),
                                  (desk.name, {"target": "scrivania", "action": "on"})):
                    self.assertTrue(validate_proposals(state, phrase, [candidate])[1])

    def test_short_names_do_not_accept_qualifiers_or_loose_matches(self):
        state = setup_verified_lights()
        for text in ("Accendi studio Obby Maria", "Spegni la luce dello studio Obby al 20%",
                     "Spegni camera degli ospiti", "Accendi la camera al 20%",
                     "Accendi camera e bagno", "Non spegnere studio", "Spegni studio Obby?",
                     "Accendi lo studio?",
                     "Accendi il sonoff dello studio", "Accendi la luce studio", "Accendi la ventola della camera"):
            with self.subTest(text=text):
                self.assertIsNone(LightFastPath().recognize(state, text, "it"))

    async def test_outdoor_shortcut_keeps_the_single_lamp_recheck(self):
        state = setup_verified_lights()
        info = state.hass_info
        tool = state.tools["regola_luminosita"]
        area, target = "luce_fuori", "light.ingresso_esterno"
        for source in (info.catalog_entities, info.entities):
            for entity in source.values():
                if entity.area_id == AREA:
                    entity.area_id = area
            source[target] = source.pop("light.outdoor")
            source[target].entity_id = target
        info.areas.pop(AREA)
        info.areas[area] = Area(area, "Luce fuori")
        tool.field_targets["stanza"].remove(AREA)
        tool.field_targets["stanza"].append(area)
        tool.name_map["stanza"]["Luce fuori"] = [area]
        state.set_home_info(info)
        agent = ConversationCoordinator(state)
        for text in ("Accendi fuori", "Spegni esterno.", "Accendi la luce fuori"):
            with self.subTest(text=text):
                plan = await agent.plan(text, text, "it")
                self.assertEqual(plan.kind, "action", plan.issues)
                self.assertEqual(plan._direct_light.light, target)
                self.assertEqual(plan.targets, (area,))
                self.assertEqual(plan.calls[0].variables, {
                    "stanza": area, "luminosita": 100 if text.startswith("Accendi") else 0})
        info.catalog_entities["light.second"] = Entity("light.second", "Seconda", area_id=area)
        state.set_home_info(info)
        self.assertIsNone(LightFastPath().recognize(state, "Accendi fuori", "it"))
        self.assertTrue(validate_proposals(state, "Accendi fuori", [
            (tool.name, {"stanza": "Luce fuori", "luminosita": 100})])[1])
        del info.catalog_entities["light.second"]
        info.catalog_entities["switch.other"] = Entity("switch.other", "Esterno", area_id=area)
        state.set_home_info(info)
        self.assertIsNone(LightFastPath().recognize(state, "Spegni esterno", "it"))
        for source in (info.catalog_entities, info.entities):
            source["light.replaced"] = source.pop(target)
            source["light.replaced"].entity_id = "light.replaced"
        state.set_home_info(info)
        self.assertIsNone(LightFastPath().recognize(state, "Accendi fuori", "it"))
        state.hass.call_service.assert_not_called()


class NamedDevicesTests(unittest.IsolatedAsyncioTestCase):
    async def test_corridor_phone_transcript_with_unexposed_members(self):
        state = setup_devices()
        for key in MEMBERS:
            del state.hass_info.entities[key]
        # A separate, unexposed wall switch owns this exact plural name.
        switch = "switch.luci_corridoio"
        state.hass_info.catalog_entities[switch] = Entity(
            switch, "Luci corridoio", area_id="generali", device_id="relay", platform="zha")
        state.set_home_info(state.hass_info)
        for text in ("Accendi luci corridoio", "Spegni le luci corridoio"):
            self.assertIsNone(LightFastPath().recognize(state, text, "it"))
        agent = ConversationCoordinator(state)
        phrases = ("il corridoio", "la luce del corridoio", "il corridoio", "il led corridoio",
                   "il LED del corridoio", "i led del corridoio", "LED del corridoio",
                   "le luci del corridoio", "le luci in corridoio", "la luce nel corridoio", "la luce in corridoio",
                   "i led corridoio", "led corridoio")
        for verb, action in (("Accendi", "on"), ("Spegni", "off")):
            for name in phrases:
                with self.subTest(verb=verb, name=name):
                    plan = await agent.handle("phone", f"{verb} {name}.", "it", dry_run=True)
                    self.assertEqual(plan.kind, "action", plan.issues)
                    self.assertEqual(plan.targets, (CORRIDOR,))
                    self.assertEqual([(c.tool_id, c.variables) for c in plan.calls],
                                     [(LIGHTS, {"target": CORRIDOR, "action": action})])
        state.recognizer.get_tool_calls_with_history.assert_not_called()
        state.hass.call_service.assert_not_called()

    def test_corridor_forms_reject_child_conflict_and_changed_membership(self):
        group = (LIGHTS, {"target": "LED corridoio", "action": "on"})
        area = ("regola_luminosita", {"stanza": "Corridoio", "luminosita": 100})
        for scenario in ("conflict", "member missing", "changed membership", "moved", "hidden"):
            state = setup_devices()
            info = state.hass_info
            for key in MEMBERS:
                del info.entities[key]
            if scenario == "conflict":
                info.catalog_entities[DESK].name = "LED del corridoio"
                info.entities[DESK].name = "LED del corridoio"
                info.catalog_entities["light.other"] = Entity("light.other", "Luci del corridoio")
            elif scenario == "member missing":
                del info.catalog_entities[MEMBERS[0]]
            elif scenario == "changed membership":
                info.entities[CORRIDOR].attributes["entity_id"] = [MEMBERS[0], DESK]
                info.catalog_entities[CORRIDOR] = deepcopy(info.entities[CORRIDOR])
            elif scenario == "moved":
                info.entities[CORRIDOR].area_id = info.catalog_entities[CORRIDOR].area_id = "bagno"
            else:
                del info.entities[CORRIDOR]
            state.set_home_info(info)
            for text in ("Accendi il LED del corridoio", "Accendi le luci del corridoio"):
                with self.subTest(scenario=scenario, text=text):
                    self.assertIsNone(LightFastPath().recognize(state, text, "it"))
                    for proposal in (group, area):
                        self.assertTrue(validate_proposals(state, text, [proposal])[1])

    def test_corridor_specific_or_negated_requests_never_select_the_group(self):
        state = setup_devices()
        for text in ("Accendi il LED del corridoio porta", "Accendi il LED corridoio ripostiglio",
                     "Accendi solo un LED del corridoio", "Non accendere il LED del corridoio",
                     "Accendi il LED del corridoio e la cucina", "Accendi il LED del corridoio?"):
            with self.subTest(text=text):
                self.assertIsNone(LightFastPath().recognize(state, text, "it"))
                self.assertTrue(validate_proposals(state, text, [(LIGHTS, {
                    "target": "LED corridoio", "action": "on",
                })])[1])

    async def test_short_corridor_commands_issue_one_group_call_for_the_two_leds(self):
        state = setup_devices()
        agent = ConversationCoordinator(state)
        for verb, action in (("Accendi", "on"), ("Spegni", "off")):
            for name in ("corridoio", "il corridoio", "la luce del corridoio", "luce corridoio"):
                with self.subTest(verb=verb, name=name):
                    plan = await agent.plan(name, f"{verb} {name}.", "it")
                    self.assertEqual(plan.targets, (CORRIDOR,), plan.issues)
                    self.assertEqual([(c.tool_id, c.variables) for c in plan.calls],
                                     [(LIGHTS, {"target": CORRIDOR, "action": action})])
        state.recognizer.get_tool_calls_with_history.assert_not_called()
        state.hass.call_service.assert_not_called()

    def test_corridor_cannot_fall_back_to_the_area_if_group_members_change(self):
        state = setup_devices()
        phrase = "Accendi il corridoio"
        state.hass_info.entities[CORRIDOR].attributes["entity_id"] = [*MEMBERS, DESK]
        state.set_home_info(state.hass_info)
        self.assertIsNone(LightFastPath().recognize(state, phrase, "it"))
        for name, args in ((LIGHTS, {"target": "LED corridoio", "action": "on"}),
                           ("regola_luminosita", {"stanza": "Corridoio", "luminosita": 100})):
            self.assertTrue(validate_proposals(state, phrase, [(name, args)])[1])

    async def test_short_room_names_target_only_their_primary_light(self):
        state = setup_room_lights()
        agent = ConversationCoordinator(state)
        for verb, action in (("Accendi", "on"), ("Spegni", "off")):
            for name, target in (("il salone", SALONE), ("salone", SALONE),
                                 ("la cucina", KITCHEN), ("cucina", KITCHEN),
                                 ("la luce cucina", KITCHEN), ("la luce della cucina", KITCHEN)):
                with self.subTest(verb=verb, name=name):
                    plan = await agent.plan(name, f"{verb} {name}.", "it")
                    self.assertEqual(plan.targets, (target,), plan.issues)
                    self.assertEqual([(c.tool_id, c.variables) for c in plan.calls],
                                     [(LIGHTS, {"target": target, "action": action})])
        state.recognizer.get_tool_calls_with_history.assert_not_called()
        state.hass.call_service.assert_not_called()

    def test_room_shortcuts_cannot_widen_to_an_area_or_redirect_to_another_bulb(self):
        state = setup_room_lights()
        for phrase, area, alternative in (("Accendi il salone", "Soggiorno", "Luce piantana"),
                                          ("Accendi la luce in soggiorno", "Soggiorno", "Luce piantana"),
                                          ("Accendi la cucina", "Cucina", "Luce veranda"),
                                          ("Accendi la luce in cucina", "Cucina", "Luce veranda")):
            for proposal in (("regola_luminosita", {"stanza": area, "luminosita": 100}),
                             (LIGHTS, {"target": alternative, "action": "on"})):
                with self.subTest(phrase=phrase, proposal=proposal):
                    self.assertTrue(validate_proposals(state, phrase, [proposal])[1])

    def test_brightness_and_plural_requests_do_not_fall_back_to_an_area(self):
        state = setup_verified_lights()
        path = LightFastPath()
        for text, area, level in (
            ("Imposta la luminosità dello Studio al 30%", "Studio", 30),
            ("Imposta la luminosità della cucina al 30%", "Cucina", 30),
            ("Metti la luce in cucina al 30%", "Cucina", 30),
            ("Accendi le luci del soggiorno", "Soggiorno", 100),
            ("Spegni le luci della cucina", "Cucina", 0),
        ):
            with self.subTest(text=text):
                self.assertIsNone(path.recognize(state, text, "it"))
                proposal = ("regola_luminosita", {"stanza": area, "luminosita": level})
                self.assertTrue(validate_proposals(state, text, [proposal])[1])

    def test_missing_adapter_cannot_fall_back_to_a_whole_room(self):
        state = setup_verified_lights()
        del state.tools[LIGHTS]
        text = "Accendi la luce in cucina"
        self.assertIsNone(LightFastPath().recognize(state, text, "it"))
        proposal = ("regola_luminosita", {"stanza": "Cucina", "luminosita": 100})
        self.assertTrue(validate_proposals(state, text, [proposal])[1])

    def test_generic_group_requires_all_members_to_be_exposed_and_does_not_replace_corridor_adapter(self):
        state = setup_devices()
        info = state.hass_info
        group = "light.gruppo_cucina"
        info.entities[group] = Entity(group, "Luci pranzo", area_id="cucina", platform="group",
                                      attributes={"entity_id": [VERANDA, DESK]})
        info.catalog_entities[group] = deepcopy(info.entities[group])
        adapter_tool = adapter("other_lights", {"Luci pranzo": [group], "Gruppo LED": [CORRIDOR]},
                               [group, CORRIDOR])
        adapter_tool.capability_domains = {"light"}
        adapter_tool.intent_actions = {"on": {"action": "on"}, "off": {"action": "off"}}
        state.tools[adapter_tool.name] = adapter_tool
        state.set_home_info(info)

        def issues(label):
            return validate_proposals(state, f"Accendi {label}", [
                (adapter_tool.name, {"target": label, "action": "on"})])[1]

        self.assertFalse(issues("Luci pranzo"))
        self.assertTrue(issues("Gruppo LED"))
        del info.entities[DESK]
        state.set_home_info(info)
        self.assertTrue(issues("Luci pranzo"))

    def test_only_the_known_kitchen_relay_can_share_the_name_of_its_light(self):
        state = setup_room_lights()
        info = state.hass_info
        relay = "switch.interruttore_cucina"
        phrase = "Accendi la cucina"
        path = LightFastPath()
        for source in (info.entities, info.catalog_entities):
            source[relay] = Entity(relay, "Luce cucina", area_id="cucina", device_id="Luce cucina", platform="zha")
        state.set_home_info(info)
        match = path.recognize(state, phrase, "it")
        self.assertIsNotNone(match)
        self.assertEqual(match.target, KITCHEN)
        self.assertFalse(validate_proposals(state, phrase, [match.proposal])[1])
        info.entities[relay].device_id = "other"
        self.assertIsNone(path.recognize(state, phrase, "it"))
        info.entities[relay].device_id = "Luce cucina"
        for source in (info.entities, info.catalog_entities):
            source["switch.other"] = Entity("switch.other", "Luce cucina", area_id="cucina", device_id="Luce cucina")
        self.assertIsNone(path.recognize(state, phrase, "it"))

    def test_incomplete_or_qualified_commands_cannot_use_room_shortcuts(self):
        state = setup_room_lights()
        for text in ("Non accendere la cucina", "Accendi il salone?", "Cucina", "Accendi la cucina al 30%",
                     "Spegni il salone e la cucina", "Accendi il riscaldamento in cucina",
                     "Accendi cucina esterna", "Accendi il salone piccolo"):
            with self.subTest(text=text):
                self.assertIsNone(LightFastPath().recognize(state, text, "it"))

    def test_shortcuts_require_exact_name_exposure_location_and_no_competing_alias(self):
        for scenario in ("alias", "hidden", "moved", "renamed", "stale", "other label"):
            state = setup_room_lights()
            info = state.hass_info
            if scenario == "alias":
                info.catalog_entities["light.other"] = Entity("light.other", "Cucina", area_id="cucina")
            elif scenario == "hidden":
                del info.entities[KITCHEN]
            elif scenario == "moved":
                for source in (info.entities, info.catalog_entities):
                    source[KITCHEN].area_id = "bagno"
            elif scenario == "renamed":
                state.tools[LIGHTS].name_map["target"].pop("Luce cucina", None)
            elif scenario == "stale":
                for source in (info.entities, info.catalog_entities):
                    source[KITCHEN].name = "Luce tavolo"
            else:
                info.catalog_entities["light.other"] = Entity("light.other", "La cucina", area_id="cucina")
            state.set_home_info(info)
            with self.subTest(scenario=scenario):
                phrase = "Spegni la cucina"
                self.assertIsNone(LightFastPath().recognize(state, phrase, "it"))
                self.assertTrue(validate_proposals(state, phrase, [
                    ("regola_luminosita", {"stanza": "Cucina", "luminosita": 0})])[1])

    async def test_luce_del_salone_keeps_the_same_single_bulb_as_luce_salone(self):
        state = setup_room_lights()
        agent = ConversationCoordinator(state)
        for verb, action in (("Accendi", "on"), ("Spegni", "off")):
            for name in ("luce salone", "la luce del salone"):
                with self.subTest(verb=verb, name=name):
                    plan = await agent.plan(name, f"{verb} {name}.", "it")
                    self.assertEqual(plan.targets, (SALONE,), plan.issues)
                    self.assertEqual([c.variables for c in plan.calls], [{"target": SALONE, "action": action}])
        state.recognizer.get_tool_calls_with_history.assert_not_called()

    def test_shared_device_name_with_sensor_and_config_switches(self):
        state = setup_devices()
        info = state.hass_info
        info.device_names["fan"] = "Ventola bagno"
        for source in (info.entities, info.catalog_entities):
            source[FAN_ID].device_id = "fan"
        for key in ("binary_sensor.opening", "switch.fan_network_led",
                    "switch.fan_detach_relay", "switch.fan_turbo_mode_5"):
            info.catalog_entities[key] = Entity(key, key, area_id="bagno", device_id="fan")
        info.entities["binary_sensor.opening"] = deepcopy(info.catalog_entities["binary_sensor.opening"])
        state.set_home_info(info)
        path = LightFastPath()
        phrase = "Accendi la ventola del bagno"
        match = path.recognize(state, phrase, "it")
        self.assertIsNotNone(match)
        self.assertEqual(match.target, FAN_ID)
        self.assertFalse(validate_proposals(state, phrase, [match.proposal])[1])
        info.entities["switch.fan_network_led"] = deepcopy(info.catalog_entities["switch.fan_network_led"])
        self.assertIsNone(path.recognize(state, phrase, "it"))
        del info.entities["switch.fan_network_led"]
        info.catalog_entities["switch.second"] = Entity("switch.second", "Relay", area_id="bagno", device_id="fan")
        self.assertIsNone(path.recognize(state, phrase, "it"))

    def test_adapter_filters_ids_labels_and_enum_without_creating_exposure(self):
        lights = adapter(LIGHTS, {"Shared": [VERANDA, DESK], "Desk": [DESK],
                                  "Hidden": ["light.bagno_principale"]}, [VERANDA, DESK])
        self.assertEqual(lights.field_targets, {"target": [VERANDA]})
        self.assertEqual(lights.name_map, {"target": {"Shared": [VERANDA]}})
        self.assertEqual(lights.tool["function"]["parameters"]["properties"]["target"]["enum"], ["Shared"])

    async def test_complete_commands_use_one_local_adapter_call(self):
        state = setup_devices()
        coordinator = ConversationCoordinator(state)
        for index, (text, name, target, action) in enumerate((
            ("Accendi la luce veranda", LIGHTS, VERANDA, "on"),
            ("Spegni la ventola del bagno", FAN, FAN_ID, "off"),
            ("Accendi la ventola bagno", FAN, FAN_ID, "on"),
            ("Accendi led corridoio", LIGHTS, CORRIDOR, "on"),
        )):
            with self.subTest(text=text):
                result = await coordinator.plan(str(index), text, "it")
                self.assertEqual(result.kind, "action", result.issues)
                self.assertEqual(result.targets, (target,))
                self.assertEqual(len(result.calls), 1)
                self.assertEqual(result.calls[0].tool_id, name)
                self.assertEqual(result.calls[0].variables, {"target": target, "action": action})
        state.recognizer.get_tool_calls_with_history.assert_not_called()
        state.hass.call_service.assert_not_called()

    def test_conflicting_names_and_changed_group_fail_closed(self):
        for scenario in ("room", "other light", "relay in another room", "extra group member",
                         "missing group member"):
            with self.subTest(scenario=scenario):
                state = setup_devices()
                info = state.hass_info
                label = "Luce veranda"
                if scenario == "room":
                    info.areas["roof"] = Area("roof", label)
                elif scenario == "other light":
                    info.catalog_entities["light.other"] = Entity("light.other", label, area_id="bagno")
                elif scenario == "relay in another room":
                    info.catalog_entities["switch.veranda_relay"].area_id = "bagno"
                else:
                    label = "LED corridoio"
                    if scenario == "extra group member":
                        info.entities[CORRIDOR].attributes["entity_id"] = [*MEMBERS, DESK]
                        info.catalog_entities[CORRIDOR] = deepcopy(info.entities[CORRIDOR])
                    else:
                        del info.entities[MEMBERS[0]]
                state.set_home_info(info)
                text = "Accendi " + label
                self.assertIsNone(LightFastPath().recognize(state, text, "it"))
                self.assertTrue(validate_proposals(state, text, [(LIGHTS, {
                    "target": label, "action": "on",
                })])[1])

    def test_model_cannot_redirect_or_duplicate_and_old_area_route_remains(self):
        state = setup_devices()
        path = LightFastPath()
        veranda = "Accendi la luce veranda"
        match = path.recognize(state, veranda, "it")
        for proposals in ([match.proposal, match.proposal], [(LIGHTS, {"target": "Scrivania", "action": "on"})],
                          [(LIGHTS, {"target": "Luce veranda", "action": "off"})]):
            self.assertTrue(validate_proposals(state, veranda, proposals)[1])
        desk = path.recognize(state, "Accendi la scrivania", "it")
        self.assertEqual((desk.proposal[0], desk.target), ("legacy_desk_toggle", DESK))
        self.assertIsNone(path.recognize(state, "Accendi la ventola del balcone", "it"))
        self.assertIsNone(path.recognize(state, "Accendi la luce veranda e la ventola bagno", "it"))
        self.assertEqual(path.recognize(state, "Accendi luce fuori", "it").target, AREA)

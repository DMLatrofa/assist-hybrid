"""Only supported room controls and verified helper states can succeed."""
from dataclasses import replace
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock
from action_validation import validate_proposals
from conversation import ConversationCoordinator
from hass_api import HomeAssistant, SatelliteInfo, ServiceAvailability, ServiceDispatchError, ServiceReceipt
from models import Area, Entity
from room_heating import SETPOINT, CONTROL, control_request, restrict_heating_tool, valid_heat_request
from test_action_validation import climate_state
from test_dispatch_reliability import HomeSocket
from test_phase7_planning import InlineExecutor


def heating():
    from copy import deepcopy
    s = climate_state()
    tool = replace(s.tools.pop("temperature"), name=SETPOINT)
    props = tool.tool["function"]["parameters"]["properties"]
    props["temperatura"] = {"type":"number", "minimum":5,"maximum":30}
    tool.field_targets = {"stanza":["studio","studio_hobby","cucina"]}
    tool.name_map["stanza"]["Cucina"] = ["cucina"]
    for label, target in (("Soggiorno", "soggiorno"), ("Camera da letto", "camera_da_letto"),
                          ("Bagno", "bagno"), ("Corridoio", "corridoio")):
        s.hass_info.areas[target] = Area(target, label)
        tool.field_targets["stanza"].append(target)
        tool.name_map["stanza"][label] = [target]
    other = deepcopy(tool)
    other.name = CONTROL
    other.intent_actions = {a:{"action":a} for a in ("on","off")}
    other.field_units = {}
    parameters = other.tool["function"]["parameters"]
    parameters["properties"].pop("temperatura")
    parameters["properties"]["action"] = {"type":"string", "enum":["on","off"]}
    parameters["required"] = ["stanza","action"]
    s.tools = {SETPOINT:tool, CONTROL:other}
    for selected in s.tools.values():
        restrict_heating_tool(selected)
    s.hass = SimpleNamespace(call_service=AsyncMock())
    s.llama_executor = InlineExecutor()
    s.provider_config = SimpleNamespace(tools=SimpleNamespace(kind="gemma"))
    s.recognizer = SimpleNamespace(get_tool_calls=lambda *_:([], ""))
    return s


class HeatingTests(unittest.IsolatedAsyncioTestCase):
    def test_room_control_cannot_resolve_to_the_global_heating_switch(self):
        state = heating()
        inventory = state.hass_info.catalog_entities
        inventory["switch.riscaldamento"] = Entity("switch.riscaldamento", "Riscaldamento")
        proposal = [(CONTROL, {"stanza": "Studio", "action": "on"})]
        text = "Accendi il riscaldamento in Studio"
        calls, issues = validate_proposals(state, text, proposal)
        self.assertEqual(issues, [])
        self.assertEqual(calls[0].variables, {"stanza": "studio", "action": "on"})
        for other in ("Accendi il riscaldamento", "Accendi il riscaldamento in Studio Hobby"):
            self.assertTrue(validate_proposals(state, other, proposal)[1])
        inventory["switch.second"] = Entity("switch.second", "Riscaldamento")
        self.assertTrue(validate_proposals(state, text, proposal)[1])

    def test_domain_and_value_are_checked_even_after_alias_reload(self):
        for value in (5, 21.5, 22, 30):
            self.assertTrue(valid_heat_request(SETPOINT, {"stanza":"studio", "temperatura":value}))
        for value in (True, "22", None, 4, 30.5, 22.3, float("nan")):
            self.assertFalse(valid_heat_request(SETPOINT, {"stanza":"studio", "temperatura":value}))
        for tool in heating().tools.values():
            self.assertNotIn("cucina", tool.field_targets["stanza"])
            self.assertNotIn("Cucina", tool.name_map["stanza"])
        self.assertFalse(valid_heat_request(CONTROL, {"stanza":"cucina", "action":"on"}))
        self.assertFalse(valid_heat_request(CONTROL, {"stanza":"studio", "action":"toggle"}))
        self.assertFalse(valid_heat_request(SETPOINT, {"stanza":"studio", "temperatura":22, "action":"on"}))

    async def test_real_setpoint_is_independent_of_enabling_heating(self):
        state = heating()
        agent = ConversationCoordinator(state)
        for q, expected, target in (
            ("Metti lo studio a 21,5 gradi.", SETPOINT, dict(stanza="studio", temperatura=21.5)),
            ("Accendi il riscaldamento in Studio", CONTROL, dict(stanza="studio", action="on")),
            ("Spegni il riscaldamento dello studio Hobby.", CONTROL, dict(stanza="studio_hobby", action="off")),
            ("Attiva il riscaldamento nello studio", CONTROL, dict(stanza="studio", action="on")),
            ("Accendi il riscaldamento in salone", CONTROL, dict(stanza="soggiorno", action="on")),
            ("Spegni il riscaldamento della camera", CONTROL, dict(stanza="camera_da_letto", action="off")),
            ("Metti il salone a 21,5 gradi.", SETPOINT, dict(stanza="soggiorno", temperatura=21.5))):
            plan = await agent.handle(q, q, "it", dry_run=True)
            self.assertEqual(plan.kind, "action", (q, plan.text,plan.issues))
            self.assertEqual([(call.tool_id,call.variables) for call in plan.calls], [(expected,target)])
        for q in ("Accendi lo Studio", "Spegni la luce in Studio", "Accendi il riscaldamento?",
                  "Non accendere il riscaldamento in Studio", "Metti lo studio a 22,3 gradi"):
            self.assertFalse((await agent.handle(q, q, "it", dry_run=True)).calls)
        state.hass.call_service.assert_not_called()

    async def test_room_radiator_dispatches_only_the_room_control(self):
        state = heating()
        state.hass_info.catalog_entities["switch.riscaldamento"] = Entity(
            "switch.riscaldamento", "Riscaldamento")
        state.hass.call_service.return_value = ServiceReceipt(
            response=None, partial_availability=False, heating_enabled=False)
        agent = ConversationCoordinator(state)
        for text, room, action in (
            ("spegni il termosifone dello studio", "studio", "off"),
            ("Accendi il termosifone nello Studio Hobby!", "studio_hobby", "on"),
            ("Disattiva il termosifone dello Studio Hobby.", "studio_hobby", "off"),
        ):
            with self.subTest(text=text):
                plan = await agent.handle(text, text, "it-IT", dry_run=True)
                self.assertEqual(plan.kind, "action", (plan.text, plan.issues))
                self.assertEqual([(call.tool_id, call.variables) for call in plan.calls],
                                 [(CONTROL, {"stanza": room, "action": action})])
        state.hass.call_service.assert_not_awaited()

        text = "spegni il termosifone dello studio"
        result = await agent.handle("dispatch", text, "it")
        self.assertEqual(result.kind, "accepted", result.issues)
        self.assertEqual(result.text, "Controllo del riscaldamento disattivato.")
        state.hass.call_service.assert_awaited_once()
        call = state.hass.call_service.await_args
        self.assertEqual(call.args, ("script", "turn_on"))
        self.assertEqual(call.kwargs["target"], {"entity_id": "script." + CONTROL})
        self.assertEqual(call.kwargs["service_data"],
                         {"variables": {"stanza": "studio", "action": "off"}})

    async def test_explicit_and_selects_both_similarly_named_rooms(self):
        state = heating()
        text = "Spegni il termosifone dello Studio e dello Studio Hobby"
        plan = await ConversationCoordinator(state).handle("pair", text, "it", dry_run=True)
        self.assertEqual(plan.targets, ("studio", "studio_hobby"))
        self.assertEqual([(call.tool_id, call.variables["action"]) for call in plan.calls],
                         [(CONTROL, "off"), (CONTROL, "off")])
        state.hass.call_service.assert_not_awaited()

    async def test_room_radiator_requires_explicit_unambiguous_rooms(self):
        state = heating()
        agent = ConversationCoordinator(state)
        for text in (
            "Spegni il termosifone",
            "Spegni i termosifoni dello studio",
            "Spegni il termosifone dello Studio o dello Studio Hobby",
            "Spegni il termosifone dello Studio Obby",
            "Non spegnere il termosifone dello studio",
            "Spegni il termosifone dello studio se fa caldo",
            "Spegni il termosifone dello studio?",
            "Spegni la valvola dello studio",
        ):
            with self.subTest(text=text):
                self.assertFalse((await agent.handle(text, text, "it")).calls)
        state.hass_info.areas["soggiorno"] = Area("soggiorno", "Studio")
        text = "Spegni il termosifone dello Studio"
        result = await agent.handle(text, text, "it")
        self.assertEqual(result.kind, "clarify")
        self.assertIn("ambiguous-target", result.issues)
        state.hass.call_service.assert_not_awaited()

    async def test_radiator_does_not_hide_competing_catalog_aliases(self):
        for alias in ("Termosifone dello Studio", "Studio"):
            state = heating()
            state.hass_info.catalog_entities["switch.duplicate"] = Entity("switch.duplicate", alias)
            agent = ConversationCoordinator(state)
            for text in ("Spegni il termosifone dello Studio",
                         "Imposta il termosifone dello Studio a 22 gradi"):
                with self.subTest(alias=alias, text=text):
                    plan = await agent.handle(text, text, "it", dry_run=True)
                    self.assertNotEqual(plan.kind, "action")
            state.hass.call_service.assert_not_awaited()

    async def test_radiator_does_not_infer_a_room_from_an_ambiguous_satellite(self):
        state = heating()
        state.hass_info.areas["soggiorno"] = Area("soggiorno", "Studio")
        agent = ConversationCoordinator(state)
        plan = await agent.handle("room", "Spegni il termosifone dello Studio", "it",
                                  satellite=SatelliteInfo(area_id="studio"), dry_run=True)
        self.assertEqual(plan.kind, "clarify")
        self.assertIn("ambiguous-target", plan.issues)
        state.hass.call_service.assert_not_awaited()

    async def test_explicit_heating_room_overrides_satellite_and_completes_phone_request(self):
        state = heating()
        state.hass_info.catalog_entities["switch.riscaldamento"] = Entity(
            "switch.riscaldamento", "Riscaldamento")
        satellite = SatelliteInfo(entity_id="assist_satellite.studio", area_id="studio")
        state.hass_info.satellites[satellite.entity_id] = "Studio"
        agent = ConversationCoordinator(state)
        rooms = {"studio": "studio", "studio Hobby": "studio_hobby", "bagno": "bagno",
                 "corridoio": "corridoio", "camera": "camera_da_letto", "salone": "soggiorno"}
        for room in set(rooms.values()) - {"studio", "studio_hobby"}:
            state.geometry.entity_areas["climate." + room] = room
        for verb, action in (("Accendi", "on"), ("Spegni", "off")):
            for noun in ("termosifone", "riscaldamento"):
                base = f"{verb} {noun}"
                for label, room in rooms.items():
                    text = f"{base} {label}"
                    with self.subTest(text=text):
                        plan = await agent.handle(text, text, "it", satellite=satellite, dry_run=True)
                        self.assertEqual(plan.kind, "action", plan.issues)
                        self.assertEqual([(c.tool_id, c.variables["action"], c.variables["stanza"])
                                          for c in plan.calls], [(CONTROL, action, room)])
                    with self.subTest(phone=base, label=label):
                        question = await agent.handle(text, base, "it", dry_run=True)
                        if base == "Spegni riscaldamento":
                            from room_heating import ROOMS
                            self.assertEqual(set(question.targets), ROOMS)
                            self.assertTrue(all(c.tool_id == CONTROL and c.variables["action"] == "off"
                                                for c in question.calls))
                            continue
                        self.assertEqual(question.kind, "clarify")
                        article = "la" if label == "camera" else "lo" if label.startswith("studio") else "il"
                        reply = await agent.handle(text, f"{article} {label}.", "it", dry_run=True)
                        self.assertEqual([(c.tool_id, c.variables) for c in reply.calls],
                                         [(CONTROL, {"stanza": room, "action": action})], reply.issues)
                text = f"{base} cucina"
                plan = await agent.handle(text, text, "it", satellite=satellite, dry_run=True)
                self.assertFalse(plan.calls)
        state.hass.call_service.assert_not_awaited()

    async def test_heating_reply_cannot_override_relay_collision_or_conflicting_target(self):
        state = heating()
        inventory = state.hass_info.catalog_entities
        inventory["switch.riscaldamento"] = Entity("switch.riscaldamento", "Riscaldamento")
        agent = ConversationCoordinator(state)
        for reply in ("Lo studio o lo studio Hobby", "La luce dello studio", "Lo studio?"):
            await agent.handle(reply, "Spegni riscaldamento", "it", dry_run=True)
            result = await agent.handle(reply, reply, "it", dry_run=True)
            self.assertFalse(result.calls, reply)
        inventory["switch.other"] = Entity("switch.other", "Riscaldamento")
        await agent.handle("collision", "Accendi riscaldamento", "it", dry_run=True)
        result = await agent.handle("collision", "Lo studio", "it", dry_run=True)
        self.assertEqual(result.kind, "clarify")
        self.assertIn("ambiguous-target", result.issues)
        self.assertFalse(result.targets)
        state.hass.call_service.assert_not_awaited()

    async def test_bare_heat_command_uses_the_registered_satellite_area(self):
        state = heating()
        entity_id = "assist_satellite.studio"
        state.hass_info.satellites[entity_id] = "Studio"
        agent = ConversationCoordinator(state)
        satellite = SatelliteInfo(entity_id=entity_id, area_id="studio")
        for text, action in (("Accendi termosifone", "on"), ("Spegni il termosifone!", "off")):
            plan = await agent.handle(text, text, "it", satellite=satellite, dry_run=True)
            self.assertEqual(plan.kind, "action", plan.issues)
            self.assertEqual(plan.targets, ("studio",))
            self.assertEqual(plan.calls[0].tool_id, CONTROL)
            self.assertEqual(plan.calls[0].variables["action"], action)
            self.assertEqual(plan.calls[0].variables["stanza"], "studio")
        unknown = SatelliteInfo(entity_id="assist_satellite.unknown", area_id="studio")
        from room_heating import ROOMS
        for device in (satellite, unknown):
            plan = await agent.handle("global", "Spegni il riscaldamento!", "it", satellite=device, dry_run=True)
            self.assertEqual(set(plan.targets), ROOMS)
        plan = await agent.handle("unknown", "Spegni termosifone", "it", satellite=unknown, dry_run=True)
        self.assertEqual(plan.kind, "clarify")
        self.assertFalse(plan.calls)
        plan = await agent.handle("phone", "Accendi riscaldamento", "it", dry_run=True)
        self.assertEqual(plan.kind, "clarify")
        reply = await agent.handle("phone", "Lo studio", "it", dry_run=True)
        self.assertEqual(reply.targets, ("studio",))
        state.hass.call_service.assert_not_awaited()

    async def test_radiator_fills_only_missing_room_in_same_chat(self):
        state = heating()
        agent = ConversationCoordinator(state)
        for reply, room in (("Lo studio.", "studio"), ("Dello Studio Hobby", "studio_hobby")):
            with self.subTest(reply=reply):
                question = await agent.handle(reply, "Spegni il termosifone.", "it", dry_run=True)
                self.assertEqual(question.kind, "clarify")
                self.assertIn("stanza", question.text.lower())
                answer = await agent.handle(reply, reply, "it", dry_run=True)
                self.assertEqual(answer.kind, "action", answer.issues)
                self.assertEqual([(c.tool_id, c.variables) for c in answer.calls],
                                 [(CONTROL, {"action": "off", "stanza": room})])
        self.assertNotEqual((await agent.handle("new", "Lo studio", "it", dry_run=True)).kind,
                            "action")
        state.hass.call_service.assert_not_awaited()

    async def test_radiator_keeps_singular_constraint_when_clarifying(self):
        state = heating()
        state.geometry.entity_areas["climate.second"] = "studio"
        agent = ConversationCoordinator(state)
        first = await agent.handle("chat", "Spegni il riscaldamento nello studio per favore",
                                   "it", dry_run=True)
        self.assertEqual(first.kind, "clarify")
        state.recognizer.get_tool_calls = lambda *_: (
            [(CONTROL, {"stanza": "Studio", "action": "off"})], "")
        answer = await agent.handle("chat", "Spegni il termosifone dello studio", "it", dry_run=True)
        self.assertNotEqual(answer.kind, "action")
        state.hass.call_service.assert_not_awaited()

    def test_radiator_must_use_authorized_controller_and_exact_verbs(self):
        state = heating()
        for bad in ("Accendı il termosifone dello Studio", "Attıva il termosifone in Studio"):
            self.assertIsNone(control_request(bad))
        alternate = "another_climate_script"
        state.tools[alternate] = replace(state.tools.pop(CONTROL), name=alternate)
        calls, issues = validate_proposals(state, "Spegni il termosifone dello Studio",
                                           [(alternate, {"stanza": "Studio", "action": "off"})])
        self.assertTrue(issues, calls)

    async def test_radiator_temperature_preserves_the_requested_value_and_room(self):
        state = heating()
        agent = ConversationCoordinator(state)
        for text, room, value in (
            ("Imposta il termosifone dello Studio a 22 gradi", "studio", 22),
            ("Metti il termosifone in Studio Hobby a 21,5 gradi.", "studio_hobby", 21.5),
        ):
            with self.subTest(text=text):
                plan = await agent.handle(text, text, "it", dry_run=True)
                self.assertEqual(plan.kind, "action", plan.issues)
                self.assertEqual([(call.tool_id, call.variables) for call in plan.calls],
                                 [(SETPOINT, {"stanza": room, "temperatura": value})])
        for text in ("Metti il termosifone dello Studio a 22,3 gradi",
                     "Imposta il termosifone dello Studio a 40 gradi",
                     "Imposta il termosifone dello Studio a 22",
                     "Non impostare il termosifone dello Studio a 22 gradi"):
            self.assertNotEqual((await agent.handle(text, text, "it")).kind, "accepted")
        state.hass.call_service.assert_not_awaited()

    async def test_a_singular_radiator_requires_exactly_one_climate_device_in_room(self):
        for count in (0, 2):
            state = heating()
            rooms = state.geometry.entity_areas
            del rooms["climate.vsm"]
            for i in range(count):
                rooms[f"climate.radiator_{i}"] = "studio"
            agent = ConversationCoordinator(state)
            for text in ("Spegni il termosifone dello Studio",
                         "Imposta il termosifone dello Studio a 22 gradi"):
                with self.subTest(text=text, count=count):
                    result = await agent.handle(text, text, "it", dry_run=True)
                    self.assertNotEqual(result.kind, "action")
                    self.assertIn("target-granularity", result.issues)
            state.hass.call_service.assert_not_awaited()

    async def test_heating_shortcut_requires_an_uncontested_offered_room(self):
        state = heating()
        agent = ConversationCoordinator(state)
        text = "Spegni il riscaldamento della camera"
        state.hass_info.catalog_entities["switch.camera"] = Entity("switch.camera", "Camera")
        self.assertFalse((await agent.handle("collision", text, "it", dry_run=True)).calls)
        del state.hass_info.catalog_entities["switch.camera"]
        state.tools[CONTROL].field_targets["stanza"].remove("camera_da_letto")
        self.assertFalse((await agent.handle("unoffered", text, "it", dry_run=True)).calls)
        state.hass.call_service.assert_not_called()

    def test_model_cannot_switch_heating_from_light_or_unqualified_room(self):
        for q in ("Accendi la luce in studio", "Accendi lo studio", "Accendi il ventilatore in studio"):
            _, issues = validate_proposals(heating(),q,[(CONTROL,dict(stanza="Studio", action="on"))])
            self.assertTrue(issues, q)
        for q,value in (("Metti lo studio a 22,3 gradi",22.3), ("Metti lo studio a +5 gradi",5)):
            self.assertTrue(validate_proposals(heating(),q,[(SETPOINT,dict(stanza="Studio",temperatura=value))])[1])

    async def test_blocking_script_checks_readback_and_never_uses_climate_directly(self):
        from contextlib import asynccontextmanager
        from unittest.mock import patch
        for wrong in (True, False):
            socket = HomeSocket(states=[("script."+SETPOINT, "off"),
                ("input_number.temperatura_obiettivo_studio", "22"),
                ("input_boolean.controllo_temperatura_studio","off")])
            receive = socket.receive_json
            async def responses():
                result = await receive()
                if socket.sent and socket.sent[-1]["type"] == "get_states" and socket.service_calls:
                    result["result"][1]["state"] = "22.0" if wrong else "21.5"
                return result
            socket.receive_json = responses
            @asynccontextmanager
            async def open_socket(*a, **kw):
                yield socket
            @asynccontextmanager
            async def open_session(*a, **kw):
                yield SimpleNamespace(ws_connect=open_socket)
            with patch("hass_api.aiohttp.ClientSession",open_session):
                call = HomeAssistant("dummy").call_service("script","turn_on",
                    service_data={"variables":{"stanza":"studio","temperatura":21.5}},
                    target={"entity_id":"script."+SETPOINT}, availability=ServiceAvailability())
                if wrong:
                    with self.assertRaisesRegex(ServiceDispatchError, "service-error"):
                        await call
                else:
                    self.assertIs((await call).heating_enabled, False)
            self.assertEqual(len(socket.service_calls),1)
            cmd=socket.service_calls[0]
            self.assertEqual((cmd["domain"],cmd["service"]),("script",SETPOINT))
            self.assertEqual(cmd["service_data"], {"stanza":"studio","temperatura":21.5})

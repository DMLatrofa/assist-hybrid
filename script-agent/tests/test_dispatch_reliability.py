"""Exercise live coordinator dispatch against a local WebSocket fixture."""

import asyncio
import unittest
from contextlib import asynccontextmanager
from copy import deepcopy
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from conversation import ConversationCoordinator
from hass_api import HomeAssistant, ServiceAvailability, ServiceDispatchError
from models import Entity, State
from test_action_validation import climate_state, state as light_state
from test_named_light_area import AREA, LIGHT, outdoor
from test_phase7_planning import InlineExecutor


class HomeSocket:
    def __init__(self, *, states=(), result=None, authentication="auth_ok"):
        self.states = [{"entity_id": entity_id, "state": state, "attributes": {}}
                       for entity_id, state in states]
        self.result = result
        self.authentication = authentication
        self.sent = []
        self.closed = asyncio.Event()

    async def send_json(self, message):
        self.sent.append(message)

    async def receive_json(self):
        if not self.sent:
            return {"type": "auth_required"}
        request = self.sent[-1]
        if request["type"] == "auth":
            return {"type": self.authentication}
        if request["type"] == "get_states":
            return {"type": "result", "id": request["id"], "success": True, "result": self.states}
        if isinstance(self.result, Exception):
            raise self.result
        return {"type": "result", "id": request["id"], "success": True, "result": {},
                **(self.result or {})}

    @property
    def service_calls(self):
        return [message for message in self.sent if message["type"] == "call_service"]


class DispatchReliabilityTests(unittest.IsolatedAsyncioTestCase):
    def coordinator(self, state, socket):
        @asynccontextmanager
        async def open_socket(*args, **kwargs):
            try:
                yield socket
            finally:
                socket.closed.set()

        @asynccontextmanager
        async def open_session(*args, **kwargs):
            yield SimpleNamespace(ws_connect=open_socket)

        session = patch("hass_api.aiohttp.ClientSession", open_session)
        session.start()
        self.addCleanup(session.stop)
        state.hass = HomeAssistant("test", "http://example.test:8123/api")
        state.hass.get_home_info = AsyncMock(return_value=deepcopy(state.hass_info))
        return ConversationCoordinator(state)

    async def test_unavailable_standalone_light_blocks_area_script_and_is_remembered(self):
        state, tool = outdoor()
        socket = HomeSocket(states=[(f"script.{tool.name}", "off"), (LIGHT, "unavailable")])
        coord = self.coordinator(state, socket)
        result = await coord.handle("phone", "Accendi luce fuori", "it")
        self.assertIn("target-unavailable", result.issues)
        self.assertEqual(socket.service_calls, [])
        last = await coord.handle("phone", "Qual è il mio ultimo comando?", "it")
        self.assertIn("indisponibil", last.text.casefold())
        self.assertNotIn("accettato", last.text.casefold())

    async def test_single_light_that_becomes_a_group_is_not_dispatched(self):
        state, tool = outdoor()
        socket = HomeSocket(states=[(f"script.{tool.name}", "off"), (LIGHT, "off")])
        socket.states[-1]["attributes"]["entity_id"] = ["light.extra"]
        result = await self.coordinator(state, socket).handle("phone", "Accendi luce fuori", "it")
        self.assertIn("target-unavailable", result.issues)
        self.assertEqual(socket.service_calls, [])

    async def test_area_blocks_when_all_lights_are_unavailable(self):
        state, tool = outdoor()
        lights = {
            "light.a": Entity("light.a", "A", area_id="corridoio"),
            "light.b": Entity("light.b", "B", area_id="corridoio"),
        }
        state.hass_info.entities.update(lights)
        state.hass_info.catalog_entities.update(lights)
        state.set_home_info(state.hass_info)
        socket = HomeSocket(states=[(f"script.{tool.name}", "off"),
                                    ("light.a", "unavailable"), ("light.b", "unavailable"),
                                    ("light.other", "on"), ("switch.corridoio", "on")])
        result = await self.coordinator(state, socket).handle("phone", "Accendi le luci del corridoio", "it")
        self.assertIn("target-unavailable", result.issues)
        self.assertEqual(socket.service_calls, [])

    async def test_mixed_light_area_reports_partial_availability_without_changing_script_target(self):
        state, tool = outdoor()
        lights = {
            "light.a": Entity("light.a", "A", area_id="corridoio"),
            "light.b": Entity("light.b", "B", area_id="corridoio"),
        }
        state.hass_info.entities.update(lights)
        state.hass_info.catalog_entities.update(lights)
        state.set_home_info(state.hass_info)
        socket = HomeSocket(states=[(f"script.{tool.name}", "off"),
                                    ("light.a", "on"), ("light.b", "unavailable")])
        coord = self.coordinator(state, socket)
        result = await coord.handle("phone", "Accendi le luci del corridoio", "it")
        self.assertEqual(result.kind, "accepted", result.text)
        self.assertIn("partial-availability", result.issues)
        self.assertIn("non disponibil", result.text.casefold())
        self.assertEqual(len(socket.service_calls), 1)
        self.assertEqual(socket.service_calls[0]["service_data"]["variables"]["stanza"], "corridoio")
        last = await coord.handle("phone", "Qual è il mio ultimo comando?", "it")
        self.assertIn("non disponibili", last.text.casefold())

    async def test_declared_group_with_an_unavailable_member_is_not_dispatched(self):
        state = light_state()
        state.recognizer = SimpleNamespace(get_tool_calls=lambda *_: (
            [("devices", {"target": "Corridoio LED", "action": "on"})], ""))
        state.llama_executor = InlineExecutor()
        socket = HomeSocket(states=[("script.devices", "off"), ("light.group", "off"),
                                    ("light.led1", "on"), ("light.led2", "unavailable")])
        result = await self.coordinator(state, socket).handle("phone", "Accendi Corridoio LED", "it")
        self.assertIn("target-unavailable", result.issues)
        self.assertEqual(socket.service_calls, [])

    async def test_verified_group_dispatch_rejects_replaced_members_or_nested_groups(self):
        for live_members, child_attrs, accepted in (
            (["light.led2", "light.led1"], {}, True),
            (["light.led1", "light.other"], {}, False),
            (["light.led1", "light.led2"], {"entity_id": ["light.other"]}, False),
        ):
            with self.subTest(live_members=live_members, child_attrs=child_attrs):
                state = light_state()
                state.recognizer = SimpleNamespace(get_tool_calls=lambda *_: (
                    [("devices", {"target": "Corridoio LED", "action": "on"})], ""))
                state.llama_executor = InlineExecutor()
                socket = HomeSocket(states=[("script.devices", "off"), ("light.group", "off"),
                                            ("light.led1", "off"), ("light.led2", "off")])
                socket.states[1]["attributes"]["entity_id"] = live_members
                socket.states[2]["attributes"] = child_attrs
                result = await self.coordinator(state, socket).handle("phone", "Accendi Corridoio LED", "it")
                if accepted:
                    self.assertEqual(result.kind, "accepted", result.issues)
                    self.assertEqual(len(socket.service_calls), 1)
                else:
                    self.assertIn("target-unavailable", result.issues)
                    self.assertEqual(socket.service_calls, [])

    async def test_batch_preflight_rechecks_declared_nested_groups(self):
        client = HomeAssistant("test")
        availability = ServiceAvailability.with_light_groups(required=("light.group",), group_members={
            "light.group": ("light.group_child", "light.a"),
            "light.group_child": ("light.b", "light.c"),
        })
        live = HomeSocket(states=[(target, "off") for target in ("script.devices", "light.group",
                           "light.group_child", "light.a", "light.b", "light.c")]).states
        live[1]["attributes"]["entity_id"] = ["light.group_child", "light.a"]
        live[2]["attributes"]["entity_id"] = ["light.c", "light.b"]
        client._registry_command = AsyncMock(return_value=live)
        await client.check_services([("script.devices", availability, {})])
        live[2]["attributes"]["entity_id"] = ["light.b", "light.a"]
        with self.assertRaisesRegex(ServiceDispatchError, "target-unavailable"):
            await client.check_services([("script.devices", availability, {})])

    async def test_disconnected_caller_during_read_does_not_dispatch(self):
        reading = asyncio.Event()
        resume = asyncio.Event()

        class PausedSocket(HomeSocket):
            async def receive_json(self):
                if self.sent and self.sent[-1]["type"] == "get_states":
                    reading.set()
                    await resume.wait()
                return await super().receive_json()

        state, tool = outdoor()
        socket = PausedSocket(states=[(f"script.{tool.name}", "off"), (LIGHT, "off")])
        coord = self.coordinator(state, socket)
        pending = asyncio.create_task(coord.handle("phone", "Accendi luce fuori", "it"))
        try:
            await asyncio.wait_for(reading.wait(), timeout=1)
            pending.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await pending
        finally:
            resume.set()
        await asyncio.wait_for(socket.closed.wait(), timeout=1)
        self.assertEqual(socket.service_calls, [])

    async def test_rejection_and_lost_acknowledgement_are_distinguished_without_resend(self):
        cases = (
            ({"success": False, "error": {"code": "service_not_found", "message": "test"}},
             "service-rejected", "failed", "rifiutato"),
            ({"success": False, "error": {"code": "unknown_error", "message": "test"}},
             "service-error", "unknown", "incerto"),
            (TimeoutError(), "service-error", "unknown", "incerto"),
            ({"id": 99}, "service-error", "unknown", "incerto"),
        )
        for reply, issue, status, recap in cases:
            with self.subTest(issue=issue, reply=reply):
                state, tool = outdoor()
                socket = HomeSocket(states=[(f"script.{tool.name}", "off"), (LIGHT, "off")], result=reply)
                coord = self.coordinator(state, socket)
                result = await coord.handle("phone", "Spegni luce fuori", "it", turn_id="test")
                self.assertEqual(result.kind, "error")
                self.assertIn(issue, result.issues)
                self.assertEqual(result.results[0]["status"], status)
                self.assertEqual(await coord.handle("phone", "Spegni luce fuori", "it", turn_id="test"), result)
                self.assertEqual(len(socket.service_calls), 1)
                last = await coord.handle("phone", "Qual è il mio ultimo comando?", "it")
                self.assertIn(recap, last.text.casefold())

    async def test_auth_failure_and_missing_script_prevent_dispatch(self):
        for socket, issue in ((HomeSocket(authentication="auth_invalid"), "service-not-sent"),
                              (HomeSocket(states=[(LIGHT, "off")]), "script-unavailable")):
            with self.subTest(issue=issue):
                state, _ = outdoor()
                result = await self.coordinator(state, socket).handle("phone", "Accendi luce fuori", "it")
                self.assertIn(issue, result.issues)
                self.assertEqual(socket.service_calls, [])

    async def test_script_only_temperature_simulation_uses_no_physical_climate_target(self):
        state = climate_state()
        name = "test_assist_regola_temperatura"
        tool = state.tools["temperature"]
        tool.tool["function"]["parameters"]["properties"]["temperatura"] = {"type": "number"}
        state.tools = {name: replace(tool, name=name)}
        state.hass_info.catalog_entities["climate.studio"] = Entity("climate.studio", "Termostato", area_id="studio")
        state.hass_info.states["climate.studio"] = State("climate.studio", "unavailable")
        state.provider_config = SimpleNamespace(tools=SimpleNamespace(kind="gemma"))
        state.recognizer = SimpleNamespace(get_tool_calls=lambda *_: ([], ""))
        state.llama_executor = InlineExecutor()
        socket = HomeSocket(states=[(f"script.{name}", "off"), ("climate.studio", "unavailable")],
                            result={"result": None})
        coord = self.coordinator(state, socket)
        preview = await coord.handle("preview", "Imposta lo Studio a 22 gradi", "it", dry_run=True)
        self.assertEqual(preview.kind, "action", preview.issues)
        self.assertEqual(socket.sent, [])
        result = await coord.handle("phone", "Imposta lo Studio a 22 gradi", "it")
        self.assertEqual(result.kind, "accepted", result.issues)
        self.assertEqual(len(socket.service_calls), 1)
        self.assertEqual(socket.service_calls[0]["domain"], "script")
        self.assertEqual(socket.service_calls[0]["target"], {"entity_id": f"script.{name}"})
        self.assertEqual(socket.service_calls[0]["service_data"]["variables"], {"stanza": "studio", "temperatura": 22})

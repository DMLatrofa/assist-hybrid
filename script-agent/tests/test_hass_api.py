# Modified for Assist Hybrid. Copyright 2026 Domenico Mattia Latrofa. Apache-2.0.
import unittest
from contextlib import asynccontextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import yaml

from action_validation import validate_proposals
from hass_api import (
    HomeAssistant,
    HomeAssistantInfo,
    SatelliteInfo,
    _apply_satellite_registry_info,
    _get_entity_filter_domains,
    _get_select_options,
    _multiple_property,
    _number_property,
    _select_property,
)
from models import Entity
from tool_mapping import HomeGeometry, map_tool_call


class FakeWebSocket:
    def __init__(self, responses):
        self.responses = iter(responses)
        self.sent = []

    async def send_json(self, message):
        self.sent.append(message)

    async def receive_json(self):
        return next(self.responses)


class CatalogRegistryTests(unittest.IsolatedAsyncioTestCase):
    async def test_full_registry_is_read_only_and_preserves_group_topology(self):
        responses = [
            {"type": "auth_required"}, {"type": "auth_ok"},
            {"success": True, "result": {"exposed_entities": {
                "light.group": {"conversation": True}}}},
            {"success": True, "result": [
                {"entity_id": "light.group", "state": "off",
                 "attributes": {"friendly_name": "Group", "entity_id": ["light.a", "light.b"]}},
                {"entity_id": "light.hidden", "state": "off",
                 "attributes": {"friendly_name": "Hidden"}}]},
            {"success": True, "result": []},
            {"success": True, "result": [{"area_id": "office", "name": "Office"}]},
            {"success": True, "result": [{"id": "device1", "name": "Desk", "area_id": "office"}]},
            {"success": True, "result": [
                {"entity_id": "light.group", "original_name": "Group", "platform": "group"},
                {"entity_id": "light.hidden", "original_name": "Hidden", "device_id": "device1"}]},
            {"success": True, "result": {"light.group": {
                "original_name": "Group", "platform": "group"}}},
        ]
        socket = FakeWebSocket(responses)
        class Context:
            def __init__(self, value):
                self.value = value
            async def __aenter__(self):
                return self.value
            async def __aexit__(self, *args):
                return False
        class Session:
            def ws_connect(self, *args, **kwargs):
                return Context(socket)
        with patch("hass_api.aiohttp.ClientSession", return_value=Context(Session())):
            info = await HomeAssistant(token="test", api_url="http://example.test:8123").get_home_info()
        self.assertEqual(set(info.entities), {"light.group"})
        self.assertEqual(set(info.catalog_entities), {"light.group", "light.hidden"})
        self.assertNotIn("light.hidden", info.states)
        self.assertEqual(info.catalog_entities["light.hidden"].area_id, "office")
        self.assertEqual(info.device_names["device1"], "Desk")
        self.assertEqual(HomeGeometry.from_info(info).group_members["light.group"],
                         ("light.a", "light.b"))
        self.assertIn("config/entity_registry/list", [m["type"] for m in socket.sent])


class SatelliteRegistryTests(unittest.TestCase):
    def test_direct_entity_area_keeps_satellite_object(self):
        satellite = SatelliteInfo(entity_id="assist_satellite.kitchen")

        _apply_satellite_registry_info(
            satellite,
            {"area_id": "kitchen", "device_id": "device-1"},
            {"device-1": {"area_id": "office"}},
        )

        self.assertIsInstance(satellite, SatelliteInfo)
        self.assertEqual("kitchen", satellite.area_id)
        self.assertEqual("device-1", satellite.device_id)

    def test_derived_device_id_is_used_for_area(self):
        satellite = SatelliteInfo(entity_id="assist_satellite.office")

        _apply_satellite_registry_info(
            satellite,
            {"area_id": None, "device_id": "device-2"},
            {"device-2": {"area_id": "office"}},
        )

        self.assertEqual("device-2", satellite.device_id)
        self.assertEqual("office", satellite.area_id)

    def test_input_device_survives_empty_registry_device(self):
        satellite = SatelliteInfo(device_id="device-3")

        _apply_satellite_registry_info(
            satellite,
            {"area_id": None, "device_id": None},
            {"device-3": {"area_id": "bedroom"}},
        )

        self.assertEqual("device-3", satellite.device_id)
        self.assertEqual("bedroom", satellite.area_id)


class EntityFilterTests(unittest.TestCase):
    def test_current_filter_object(self):
        self.assertEqual(
            {"light"},
            _get_entity_filter_domains({"filter": {"domain": "light"}}),
        )

    def test_legacy_filter_list(self):
        self.assertEqual(
            {"light", "switch"},
            _get_entity_filter_domains({"filter": [{"domain": ["light", "switch"]}]}),
        )

    def test_filter_alternatives_combine_domains(self):
        self.assertEqual(
            {"light", "switch"},
            _get_entity_filter_domains(
                {"filter": [{"domain": "light"}, {"domain": "switch"}]}
            ),
        )

    def test_unrestricted_filter_alternative_does_not_restrict_domains(self):
        self.assertIsNone(
            _get_entity_filter_domains(
                {"filter": [{"domain": "light"}, {"device_class": "outlet"}]}
            )
        )

    def test_shorthand_domain_restricts_domains(self):
        # `entity: {domain: calendar}` predates `filter` and is still valid, so a
        # field written that way must not be offered every exposed entity.
        self.assertEqual(
            {"calendar"},
            _get_entity_filter_domains({"domain": "calendar"}),
        )

    def test_shorthand_domain_list_restricts_domains(self):
        self.assertEqual(
            {"light", "switch"},
            _get_entity_filter_domains({"domain": ["light", "switch"]}),
        )

    def test_shorthand_without_domain_does_not_restrict_domains(self):
        self.assertIsNone(_get_entity_filter_domains({"device_class": "outlet"}))
        self.assertIsNone(_get_entity_filter_domains({}))

    def test_filter_beats_shorthand_domain(self):
        self.assertEqual(
            {"calendar"},
            _get_entity_filter_domains(
                {"domain": "light", "filter": {"domain": "calendar"}}
            ),
        )


class EntitySelectorTests(unittest.IsolatedAsyncioTestCase):
    async def build_tool(self, selector, *, exposed=True):
        lights = [
            Entity("light.desk", "Scrivania", device_id="desk"),
            Entity("light.hall", "Corridoio", device_id="hallway"),
            Entity("switch.presa", "Presa"),
        ]
        entities = {entity.entity_id: entity for entity in lights} if exposed else {}
        self.info = HomeAssistantInfo(
            {}, entities, {}, {},
            catalog_entities={**entities, "light.hidden": Entity("light.hidden", "Nascosta")},
            device_names={"desk": "Lampada PC", "hallway": "LED"},
        )
        websocket = FakeWebSocket([
            {"type": "auth_required"},
            {"type": "auth_ok"},
            {"success": True, "result": {"exposed_entities": {
                "script.entity_control": {"conversation": True}}}},
            {"success": True, "result": [{"entity_id": "script.entity_control"}]},
            {"success": True, "result": {"script": {}}},
            {"success": True, "result": {"config": {
                "description": "Control the selected light",
                "fields": {
                    "target": {"required": True, "selector": {"entity": selector}},
                    "action": {"required": True, "selector": {"select": {"options": ["on", "off"]}}},
                },
            }}},
        ])

        @asynccontextmanager
        async def open_context(value):
            yield value

        session = SimpleNamespace(ws_connect=lambda *args, **kwargs: open_context(websocket))
        with patch("hass_api.aiohttp.ClientSession", return_value=open_context(session)):
            [tool] = await HomeAssistant(token="test").get_script_tools(self.info)
        tool.intent_actions = {"on": {"action": "on"}}
        return tool

    def proposals(self, tool, name):
        state = SimpleNamespace(tools={tool.name: tool}, hass_info=self.info,
                                geometry=HomeGeometry.from_info(self.info))
        return validate_proposals(state, f"Accendi {name}",
                                  [(tool.name, {"target": name, "action": "on"})])

    async def test_include_entities_limits_script_targets_to_exposed_domain_matches(self):
        tool = await self.build_tool({
            "filter": {"domain": "light"},
            "include_entities": ["light.desk", "light.hidden", "switch.presa"],
        })

        _, issues = self.proposals(tool, "Corridoio")
        self.assertIn("ineligible-target", issues)
        calls, issues = self.proposals(tool, "Scrivania")
        self.assertEqual([], issues)
        self.assertEqual("light.desk", calls[0].variables["target"])
        self.assertEqual(["light.desk"], tool.field_targets["target"])
        self.assertEqual({"Scrivania": ["light.desk"], "Lampada PC": ["light.desk"]},
                         tool.name_map["target"])

    async def test_exclude_entities_removes_allowed_entities_and_their_device_names(self):
        tool = await self.build_tool({
            "include_entities": ["light.desk", "light.hall"],
            "exclude_entities": ["light.hall"],
        })

        self.assertEqual(["light.desk"], tool.field_targets["target"])
        self.assertNotIn("LED", tool.name_map["target"])
        self.assertFalse(map_tool_call(tool, {"target": "Corridoio", "action": "on"}).can_run)

    async def test_empty_include_list_does_not_accept_an_arbitrary_entity(self):
        tool = await self.build_tool({"include_entities": []})

        self.assertFalse(map_tool_call(tool, {"target": "Corridoio", "action": "on"}).can_run)
        self.assertEqual([], tool.field_targets["target"])
        self.assertEqual({}, tool.name_map["target"])

    async def test_empty_exposure_remains_an_entity_field(self):
        tool = await self.build_tool({}, exposed=False)

        self.assertFalse(map_tool_call(tool, {"target": "light.hidden", "action": "on"}).can_run)
        self.assertEqual("entity", tool.field_kinds["target"])
        self.assertEqual([], tool.field_targets["target"])

    async def test_empty_multiple_entity_selector_rejects_an_empty_array(self):
        tool = await self.build_tool({"multiple": True, "include_entities": ["light.hidden"]})

        self.assertFalse(map_tool_call(tool, {"target": [], "action": "on"}).can_run)
        self.assertEqual([], tool.field_targets["target"])


class BlueprintTests(unittest.TestCase):
    """The bundled examples are what people copy, so keep them parseable."""

    def _blueprints(self):
        blueprint_dir = Path(__file__).parent.parent / "blueprints"
        paths = sorted(blueprint_dir.glob("*.yaml"))
        self.assertTrue(paths, "No blueprints found")
        return [(path, yaml.safe_load(path.read_text("utf-8"))) for path in paths]

    def test_entity_fields_declare_a_domain(self):
        for path, blueprint in self._blueprints():
            for field_key, field_info in (blueprint.get("fields") or {}).items():
                selector = field_info.get("selector") or {}
                if "entity" not in selector:
                    continue

                with self.subTest(blueprint=path.name, field=field_key):
                    self.assertIsNotNone(
                        _get_entity_filter_domains(selector["entity"] or {}),
                        f"{field_key} is offered every exposed entity",
                    )

    def test_calendar_event_targets_calendars(self):
        path = Path(__file__).parent.parent / "blueprints/create_calendar_event.yaml"
        blueprint = yaml.safe_load(path.read_text("utf-8"))
        fields = blueprint["fields"]

        self.assertEqual(
            {"calendar"},
            _get_entity_filter_domains(fields["calendar"]["selector"]["entity"]),
        )
        self.assertEqual({"datetime": None}, fields["start"]["selector"])
        self.assertEqual({"duration": None}, fields["duration"]["selector"])
        self.assertTrue(
            all(fields[key].get("required") for key in fields),
            "Every field is needed to create an event",
        )


class SelectorSchemaTests(unittest.TestCase):
    def test_labelled_select_options_use_submitted_values(self):
        self.assertEqual(
            ["low", "high", "auto"],
            _get_select_options(
                {
                    "options": [
                        {"label": "Low speed", "value": "low"},
                        {"label": "High speed", "value": "high"},
                        "auto",
                    ]
                }
            ),
        )

    def test_multiple_selector_wraps_item_schema(self):
        self.assertEqual(
            {
                "type": "array",
                "items": {"type": "string", "enum": ["Kitchen", "Office"]},
                "uniqueItems": True,
            },
            _multiple_property({"type": "string", "enum": ["Kitchen", "Office"]}),
        )

    def test_number_step_is_not_a_runtime_constraint(self):
        self.assertEqual(
            {"type": "number", "minimum": 0.5, "maximum": 10},
            _number_property({"min": 0.5, "max": 10, "step": 1}),
        )

    def test_custom_select_accepts_values_outside_suggestions(self):
        self.assertEqual(
            {"type": "string"},
            _select_property({"options": ["suggestion"], "custom_value": True}),
        )


class ScriptConfigTests(unittest.IsolatedAsyncioTestCase):
    async def test_loads_description_and_fields_from_script_config(self):
        websocket = FakeWebSocket(
            [
                {
                    "success": True,
                    "result": {
                        "config": {
                            "alias": "Notify Mike (Test)",
                            "description": "Notify Mike with a message",
                            "fields": {"message": {"required": True}},
                        }
                    },
                }
            ]
        )
        hass = HomeAssistant(token="token")
        current_id = 0

        def next_id():
            nonlocal current_id
            current_id += 1
            return current_id

        configs = await hass._get_script_configs(websocket, next_id, {"notify_mike"})

        self.assertEqual(
            "Notify Mike with a message",
            configs["notify_mike"]["description"],
        )
        self.assertEqual(
            [
                {
                    "id": 1,
                    "type": "script/config",
                    "entity_id": "script.notify_mike",
                }
            ],
            websocket.sent,
        )

    async def test_stops_when_script_config_command_is_unsupported(self):
        websocket = FakeWebSocket(
            [
                {
                    "success": False,
                    "error": {"code": "unknown_command"},
                }
            ]
        )
        hass = HomeAssistant(token="token")

        configs = await hass._get_script_configs(
            websocket, iter(range(1, 10)).__next__, {"one", "two"}
        )

        self.assertEqual({}, configs)
        self.assertEqual(1, len(websocket.sent))


if __name__ == "__main__":
    unittest.main()

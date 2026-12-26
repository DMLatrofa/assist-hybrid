"""Keep the script planner and explicit choices when the Assist catalog changes."""
import copy
import os
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import AsyncMock, patch

import action_validation
import automatic_home as auto
import room_lights
from conversation import ConversationCoordinator
from models import Area, Entity
from test_named_devices import setup_verified_lights


class ScriptDiscoveryTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        state = self.state = setup_verified_lights()
        state.auto_scripts = True
        state.configuration_revision = 0
        state.model_rebuilding = threading.Event()
        state.reload_lock = threading.Lock()
        state.all_tools = list(state.tools.values())

    async def test_area_alias_requires_an_existing_single_light_route(self):
        state = self.state
        info = state.hass_info
        info.areas["ospiti"] = Area("ospiti", "Ospiti", ["Foresteria"])
        key = "light.guest"
        for entries in (info.entities, info.catalog_entities):
            entries[key] = Entity(key, "Lampada lettura", area_id="ospiti")
        tool = state.tools["regola_luminosita"]
        tool.name_map["stanza"]["Ospiti"] = ["ospiti"]
        tool.field_targets["stanza"].append("ospiti")
        tool.tool["function"]["parameters"]["properties"]["stanza"]["enum"].append("Ospiti")
        state.set_home_info(info)
        action_validation.index_assist(state)
        agent = ConversationCoordinator(state)
        plan = await agent.plan("a", "Accendi foresteria", "it")
        self.assertEqual(plan.targets, ("ospiti",), plan.issues)
        self.assertEqual(plan._direct_light.light, key)
        self.assertNotIn("ospiti", state.overrides.room_lights)
        state.hass.get_home_info = AsyncMock(return_value=copy.deepcopy(info))
        state.hass.get_home_info.return_value.catalog_entities["light.b"] = Entity("light.b", "B", area_id="ospiti")
        self.assertFalse(await agent._same_single_light(plan._direct_light))
        state.configuration_revision += 1
        self.assertEqual(room_lights.inferred(state), {})

    async def test_explicit_exception_wins_and_changed_revision_reindexes(self):
        state = self.state
        state.hass_info.areas["custom"] = Area("custom", "Study")
        state.hass_info.entities["light.custom"] = Entity("light.custom", "Reading", area_id="custom")
        action_validation.index_assist(state)
        self.assertIn("study", room_lights.inferred(state))
        aliases = action_validation.catalog_aliases(state)
        self.assertIs(aliases, action_validation.catalog_aliases(state))
        state.overrides.room_lights["custom"] = dict(target="light.custom", aliases=["lettura"])
        state.configuration_revision += 1
        self.assertIsNot(aliases, action_validation.catalog_aliases(state))
        action_validation.index_assist(state)
        self.assertNotIn("study", room_lights.inferred(state))

    @patch.dict(os.environ, {}, clear=True)
    def test_explicit_environment_beats_opt_in_file(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "providers.json"
            marker = path.with_name("assist-discovery.enabled")
            self.assertFalse(auto.enabled(path))
            marker.touch()
            self.assertTrue(auto.enabled(path))
            os.environ["HYBRID_DISCOVERY"] = "false"
            self.assertFalse(auto.enabled(path))
            os.environ["HYBRID_DISCOVERY"] = "true"
            marker.unlink()
            self.assertTrue(auto.enabled(path))

    async def test_background_refresh_does_not_save_or_prune(self):
        state = self.state
        state.hass.get_home_info = AsyncMock(return_value=copy.deepcopy(state.hass_info))
        tools = copy.deepcopy(state.all_tools)
        state.overrides.scripts.configure_actions(state.all_tools)
        state.hass.get_script_tools = AsyncMock(return_value=tools)
        with patch("alias_admin.apply_candidate") as apply:
            self.assertFalse(await auto.refresh(state))
            self.assertGreater(state.discovery_checked, 0)
            tools[0].description += " updated"
            self.assertTrue(await auto.refresh(state))
            apply.assert_called_once()
            self.assertEqual(apply.call_args.kwargs, {"prune": False, "persist": False})
            with state.reload_lock:
                self.assertFalse(await auto.refresh(state))

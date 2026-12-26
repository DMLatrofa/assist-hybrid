"""Discovery and exception regression tests using only synthetic device data."""
import copy
import json
import os
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch

from flask import Flask

import automatic_home as auto
import home_profile as hp
import home_web
import overrides
from conversation import ConversationCoordinator
from models import Area
from test_home_profile import fixture


def example(root):
    state, _ = fixture()
    state.provider_path = Path(root) / "providers.json"
    state.overrides = overrides.Overrides()
    state.all_tools = []
    state.reload_lock = threading.Lock()
    state.set_home_info = lambda info: setattr(state, "hass_info", info)
    info = state.hass_info
    info.areas["test"] = Area("test", "Office", ["Studio"])
    info.areas["second"] = Area("second", "Hall", ["Corridoio"])
    for key, name in zip(info.entities, ("Desk lamp", "Ceiling lamp", "Office radiator",
                                         "Hall radiator", "Office temperature", "Fan", "Shopping list")):
        info.entities[key].name = name
    for key in ("light.lamp", "climate.blue"):
        info.entities[key].area_id = "second"
    with patch.dict(os.environ, HYBRID_DISCOVERY="true", HYBRID_START_RESTRICTED="false"):
        auto.configure(state, state.provider_path)
    return state


class DiscoveryTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.state = example(tmp.name)
        self.info = self.state.hass_info
        self.agent = ConversationCoordinator(self.state)

    async def say(self, text, lang="it"):
        return await self.agent.handle("example", text, lang, dry_run=True)

    async def test_no_setup_or_calls(self):
        for text, lang, target in [
            ("Accendi studio", "it", "light.desk"), ("Turn off the office light", "en", "light.desk"),
            ("Spegni corridoio", "it", "light.lamp"), ("Accendi il termosifone dello studio", "it", "climate.red"),
            ("Turn on heating in the hall", "en", "climate.blue"), ("Run fan", "en", "script.fan"),
        ]:
            with self.subTest(text=text):
                self.assertEqual((await self.say(text, lang)).targets, (target,))
        self.assertIn("20.5", (await self.say("Quanti gradi ci sono in studio?")).text)
        self.state.hass.call_service.assert_not_awaited()

    async def test_lighting_command_does_not_start_thermostat(self):
        plan = await self.say("Accendi corridoio e metti lo studio a 22 gradi")
        self.assertEqual(plan.preview[1]["data"], {"temperature": 22.0})

    async def test_changed_exposure_blocks_before_sync_and_updates_without_restarting(self):
        fresh = copy.deepcopy(self.info)
        del fresh.entities["light.desk"]
        self.state.hass.get_home_info.return_value = fresh
        self.assertFalse((await self.say("Accendi studio")).targets)
        self.assertTrue(await auto.refresh(self.state))
        self.assertFalse((await self.say("Accendi studio")).targets)
        self.assertEqual((await self.say("Accendi corridoio")).targets, ("light.lamp",))
        self.assertFalse(await auto.refresh(self.state))
        self.state.hass.call_service.assert_not_awaited()

    async def test_telemetry_ignored_and_busy_refresh_deferred(self):
        fresh = copy.deepcopy(self.info)
        fresh.states["light.desk"].state = "on"
        self.state.hass.get_home_info.return_value = fresh
        self.assertFalse(await auto.refresh(self.state))
        fresh.areas["test"].aliases.append("Study")
        with self.state.reload_lock:
            self.assertFalse(await auto.refresh(self.state))
        self.assertTrue(await auto.refresh(self.state))
        self.assertEqual((await self.say("Turn on study", "en")).targets, ("light.desk",))

    async def test_ambiguous_light_and_exception(self):
        self.info.entities["light.lamp"].area_id = "test"
        self.state.home_profile = auto.build(self.info, {})
        self.assertFalse((await self.say("Accendi studio")).targets)
        row = hp.catalog(self.info)["light.desk"]
        rules, self.state.home_profile = auto.exception(self.state, self.info,
            dict(id=row["id"], pin=auto.pin(row), primary=True))
        self.assertEqual((await self.say("Accendi studio")).targets, ("light.desk",))
        self.info.entities["light.desk"].device_id = "replacement"
        self.state.home_profile = auto.build(self.info, rules)
        self.assertIn("light.desk", self.state.home_profile["stale"])
        self.assertFalse((await self.say("Accendi studio")).targets)
        self.assertFalse((await self.say("Spegni tutte le luci")).targets)

    async def test_group_only_once_and_no_overlapping_groups(self):
        self.info.states["light.desk"].attributes["entity_id"] = ["light.lamp"]
        self.state.home_profile = auto.build(self.info, {})
        self.assertEqual((await self.say("Spegni tutte le luci")).targets, ("light.desk",))
        for key in ("light.desk", "light.lamp"):
            self.info.states[key].attributes["entity_id"] = ["light.hidden"]
        self.state.home_profile = auto.build(self.info, {})
        self.assertFalse((await self.say("Spegni tutte le luci")).targets)


class ExceptionTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.state = example(tmp.name)
        app = Flask(__name__)
        home_web.install(app, self.state)
        self.client = app.test_client()
        self.config = self.client.get("/house/config").json
        row = self.config["catalog"][0]
        self.params = dict(id=row["id"], pin=row["pin"], revision=self.config["revision"],
                           aliases=["Reading spot"], confirm=True)

    def test_save_reload_reset_and_stale_form(self):
        preview = self.client.post("/house/preview", json=dict(self.params, text="Turn on reading spot", language="en"))
        self.assertEqual(preview.json["preview"][0]["target"], "light.desk")
        self.assertEqual(json.loads((self.root / auto.FILE).read_bytes()), {})
        self.assertEqual(self.client.post("/house/save", json=self.params).status_code, 200)
        self.assertEqual(self.client.post("/house/save", json=self.params).status_code, 409)
        self.assertFalse((self.root / hp.FILE).exists())
        self.assertEqual(list(example(self.root).auto_exceptions), ["light.desk"])
        revision = self.client.get("/house/config").json["revision"]
        self.assertEqual(self.client.post("/house/save", json=dict(self.params, reset=True, revision=revision)).status_code, 200)
        self.assertEqual(example(self.root).auto_exceptions, {})
        self.state.hass.call_service.assert_not_awaited()

    def test_conflicts_unknown_ids_reserved_and_stale(self):
        for changes in (dict(id="light.hidden"), dict(aliases=["hall"]), dict(aliases=["spegni tutto"]),
                        dict(primary=True, exclude=True), dict(pin="invalid"), dict(confirm=False)):
            self.assertEqual(self.client.post("/house/save", json=dict(self.params, **changes)).status_code, 400)
        self.assertEqual(json.loads((self.root / auto.FILE).read_bytes()), {})

    @patch.dict(os.environ, HYBRID_DISCOVERY="true", HYBRID_START_RESTRICTED="false")
    def test_scripts_and_manual_never_expand(self):
        with tempfile.TemporaryDirectory() as work:
            path = Path(work) / "providers.json"
            self.state.overrides.scripts.enabled.add("special")
            auto.configure(self.state, path)
            self.state.overrides.scripts.enabled.clear()
            auto.configure(self.state, path)
            self.assertTrue(self.state.auto_scripts)
            self.assertFalse(self.state.home_profile["active"])
            self.assertEqual(self.client.post("/house/save", json=self.params).status_code, 409)
            hp.save(path.with_name(hp.FILE), dict(hp.EMPTY, active=True))
            auto.configure(self.state, path)
            self.assertFalse(self.state.auto_scripts)
            self.assertEqual(self.state.home_profile["items"], [])

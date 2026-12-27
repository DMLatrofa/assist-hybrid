"""Primary-light selections should never grant new access or dispatch an action."""
from copy import deepcopy
from pathlib import Path
import re
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, patch

import overrides
import room_lights as rl
from action_validation import validate_proposals
from conversation import ConversationCoordinator, script_availability
from hass_api import ServiceDispatchError
from fast_intents import LightFastPath
from models import Area, Entity
from test_named_devices import setup_verified_lights, setup_devices, KITCHEN, VERANDA, SALONE, CORRIDOR, MEMBERS, LIGHTS
from web_server import make_web_server


def configure(state, area, target, aliases):
    preview = rl.proposal(state, dict(area=area, target=target, aliases=aliases))
    state.overrides = rl.candidate(state, preview)
    return preview


class RoomTests(unittest.IsolatedAsyncioTestCase):
    async def test_short_aliases_never_rename_explicit_devices(self):
        state = setup_verified_lights()
        agent = ConversationCoordinator(state)
        preview = configure(state, "cucina", VERANDA, ["cucina", "zona pranzo"])
        self.assertEqual(preview["previous_target_name"].lower(), "luce cucina")
        for text, expected in (("la cucina", VERANDA), ("zona pranzo", VERANDA), ("la zona pranzo", VERANDA),
                               ("la luce in cucina", VERANDA), ("la luce nella zona pranzo", VERANDA),
                               ("luce cucina", KITCHEN), ("la luce veranda", VERANDA),
                               ("il salone", SALONE), ("studio", "light.esempio_studio"), ("studio hobby", "light.esempio_hobby")):
            for verb, action in (("Accendi", "on"), ("Spegni", "off")):
                plan = await agent.handle("a", f"{verb} {text}.", "it", dry_run=True)
                self.assertEqual(plan.kind, "action", (text, plan.issues))
                self.assertEqual([c.variables for c in plan.calls], [{"target": expected, "action": action}])
        self.assertTrue(validate_proposals(state, "Accendi cucina", [
            (LIGHTS, {"target": "Luce cucina", "action": "on"})])[1])
        state.recognizer.get_tool_calls_with_history.assert_not_called()
        state.hass.call_service.assert_not_called()

    def test_removed_room_name_cannot_expand_to_area(self):
        state = setup_verified_lights()
        configure(state, "soggiorno", SALONE, ["sala"])
        for text in ("Spegni soggiorno", "Spegni la luce in soggiorno"):
            self.assertIsNone(LightFastPath().recognize(state, text, "it"))
            self.assertTrue(validate_proposals(state, text, [
                ("regola_luminosita", {"stanza": "Soggiorno", "luminosita": 0})])[1])
        self.assertEqual(LightFastPath().recognize(state, "Spegni sala", "it").target, SALONE)

    def test_bad_labels_or_cross_room_targets_are_not_authorized(self):
        state = setup_verified_lights()
        for label in ("studio", "studio Hobby", "scrivania", "piantana", "riscaldamento",
                      "spegni camera", "la luce", "non", "led corridoio porta", "salone", "luce salone",
                      "scrivania in studio", "zona studio", "comodino camera", "piantana destra"):
            with self.subTest(label=label), self.assertRaises(ValueError):
                configure(state, "cucina", KITCHEN, [label])
        for target in (SALONE, "switch.interruttore_cucina", "light.missing", "light.esempio_studio"):
            with self.subTest(target=target), self.assertRaises(ValueError):
                configure(state, "cucina", target, ["cucina"])

    async def test_configured_shortcut_in_api_profile(self):
        state = setup_verified_lights()
        state.provider_config = SimpleNamespace(tools=SimpleNamespace(kind="api"))
        configure(state, "cucina", VERANDA, ["ristoro"])
        plan = await ConversationCoordinator(state).plan("a", "Accendi ristoro", "it")
        self.assertEqual(plan.targets, (VERANDA,), plan.issues)
        state.recognizer.get_tool_calls_with_history.assert_not_called()

    async def test_explicit_light_keeps_its_identity_with_provider_profiles(self):
        for kind in ("local", "api", "chatgpt"):
            state = setup_verified_lights()
            state.provider_config = SimpleNamespace(tools=SimpleNamespace(kind=kind))
            configure(state, "cucina", VERANDA, ["cucina"])
            agent = ConversationCoordinator(state)
            for phrase, target in (("la luce della cucina", KITCHEN), ("luce cucina", KITCHEN),
                                   ("la luce in cucina", VERANDA), ("cucina", VERANDA)):
                for verb, action in (("Accendi", "on"), ("Spegni", "off")):
                    with self.subTest(kind=kind, phrase=phrase, verb=verb):
                        plan = await agent.plan("a", f"{verb} {phrase}.", "it")
                        self.assertEqual([c.variables for c in plan.calls],
                                         [{"target": target, "action": action}], plan.issues)
            state.recognizer.get_tool_calls_with_history.assert_not_called()
            state.hass.call_service.assert_not_called()

    async def test_explicit_light_cannot_bypass_a_conflicting_name(self):
        state = setup_verified_lights()
        state.provider_config = SimpleNamespace(tools=SimpleNamespace(kind="local"))
        configure(state, "cucina", KITCHEN, ["cucina"])
        info = state.hass_info
        info.catalog_entities["light.other"] = Entity("light.other", "Luce della cucina")
        state.set_home_info(info)
        proposed = (LIGHTS, {"target": "Luce cucina", "action": "on"})
        state.recognizer.get_tool_calls_with_history.return_value = ([proposed], "")
        plan = await ConversationCoordinator(state).plan("a", "Accendi la luce della cucina", "it")
        self.assertNotEqual(plan.kind, "action")
        self.assertFalse(plan.calls)
        state.hass.call_service.assert_not_called()

    async def test_named_fan_still_uses_selected_provider(self):
        state = setup_verified_lights()
        state.provider_config = SimpleNamespace(tools=SimpleNamespace(kind="api"))
        state.recognizer.get_tool_calls_with_history.return_value = ([], "")
        plan = await ConversationCoordinator(state).plan("a", "Accendi la ventola del bagno", "it")
        state.recognizer.get_tool_calls_with_history.assert_called_once()
        self.assertFalse(plan.calls)
        state.hass.call_service.assert_not_called()

    async def test_check_pinned_group_in_live_states(self):
        state = setup_devices()
        configure(state, "corridoio", CORRIDOR, ["ingresso"])
        plan = await ConversationCoordinator(state).plan("a", "Accendi ingresso", "it")
        call = plan.calls[0]
        check = script_availability(state, call)
        states = dict.fromkeys((*check.required, call.script_id), "off")
        attrs = {CORRIDOR: {"entity_id": list(reversed(MEMBERS))}}
        self.assertFalse(check.check(states, call.script_id, attrs))
        for values in ([], [*MEMBERS, "light.extra"], [MEMBERS[0]], None):
            with self.assertRaises(ServiceDispatchError):
                check.check(states, call.script_id, {CORRIDOR: {"entity_id": values}})
        with self.assertRaises(ServiceDispatchError):
            check.check(states, call.script_id, {**attrs, MEMBERS[0]: {"entity_id": ["light.extra"]}})

    def test_new_collision_and_changed_group_stop_existing_binding(self):
        state = setup_verified_lights()
        configure(state, "cucina", VERANDA, ["cucina", "ristoro"])
        state.hass_info.catalog_entities["switch.other"] = Entity("switch.other", "Ristoro")
        self.assertIsNone(LightFastPath().recognize(state, "Accendi ristoro", "it"))
        del state.hass_info.entities[VERANDA]
        self.assertIsNone(LightFastPath().recognize(state, "Accendi cucina", "it"))
        state = setup_devices()
        configure(state, "corridoio", CORRIDOR, ["corridoio", "ingresso"])
        self.assertEqual(LightFastPath().recognize(state, "Spegni ingresso", "it").target, CORRIDOR)
        state.hass_info.entities[CORRIDOR].attributes["entity_id"] = [MEMBERS[0]]
        self.assertIsNone(LightFastPath().recognize(state, "Accendi ingresso", "it"))

    async def test_new_area_can_use_only_one_exposed_light_and_rechecks_before_dispatch(self):
        state = setup_verified_lights()
        info = state.hass_info
        info.areas["ospiti"] = Area("ospiti", "Ospiti")
        target = "light.lampada_ospiti"
        for entries in (info.entities, info.catalog_entities):
            entries[target] = Entity(target, "Lampada lettura", area_id="ospiti")
        tool = state.tools["regola_luminosita"]
        tool.name_map["stanza"]["Ospiti"] = ["ospiti"]
        tool.field_targets["stanza"].append("ospiti")
        tool.tool["function"]["parameters"]["properties"]["stanza"]["enum"].append("Ospiti")
        state.set_home_info(info)
        configure(state, "ospiti", target, ["ospiti", "foresteria"])
        agent = ConversationCoordinator(state)
        plan = await agent.plan("a", "Accendi foresteria", "it")
        self.assertEqual(plan.targets, ("ospiti",), plan.issues)
        self.assertEqual(plan._direct_light.light, target)
        state.hass.get_home_info = AsyncMock(return_value=deepcopy(info))
        self.assertTrue(await agent._same_single_light(plan._direct_light))
        state.hass.get_home_info.return_value.catalog_entities["light.b"] = Entity("light.b", "B", area_id="ospiti")
        self.assertFalse(await agent._same_single_light(plan._direct_light))


class RoomWebTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.state = state = setup_verified_lights()
        state.overrides_path = Path(tmp.name) / "overrides.yaml"
        state.all_tools = list(state.tools.values())
        state.overrides.scripts.enabled = set(state.tools)
        for k, tool in state.tools.items():
            state.overrides.scripts.actions[k] = deepcopy(tool.intent_actions)
            state.overrides.scripts.domains[k] = set(tool.capability_domains)
        state.hass.get_home_info = AsyncMock(side_effect=lambda: deepcopy(state.hass_info))
        state.hass.get_script_tools = AsyncMock(side_effect=lambda *_: deepcopy(state.all_tools))
        self.client = make_web_server(state, Path(__file__).parents[1] / "src/benchmark.yaml").test_client()
        html = self.client.get("/alias").get_data(as_text=True)
        self.csrf = re.search(r'name="alias-csrf" content="([^"]+)"', html).group(1)
        self.params = dict(revision=0, area="cucina", target=VERANDA, aliases=["cucina", "ristoro"])

    def post(self, url, **data):
        return self.client.post("/alias/rooms/" + url, json=data, headers={"X-Admin-CSRF": self.csrf})

    def test_consent_replay_persistence_and_reset(self):
        self.assertEqual(self.client.post("/alias/rooms/propose", json=self.params).status_code, 403)
        result = self.post("propose", **self.params)
        self.assertEqual(result.status_code, 200, result.json)
        token = result.json["token"]
        self.assertEqual(self.post("confirm", token=token).status_code, 400)
        self.assertFalse(self.state.overrides_path.exists())
        result = self.post("confirm", token=token, consent=True)
        self.assertEqual(result.status_code, 200, result.json)
        self.assertEqual(self.post("confirm", token=token, consent=True).status_code, 409)
        self.assertEqual(self.post("propose", **self.params).status_code, 409)
        self.assertEqual(self.state.configuration_revision, 1)
        cfg = overrides.load(self.state.overrides_path)
        self.assertEqual(cfg.room_lights["cucina"]["target"], VERANDA)
        self.assertEqual(cfg.names.by_kind["entity"]["light.esempio_studio"], ["scrivania"])
        reset = self.post("propose", area="cucina", reset=True, revision=1)
        self.assertEqual(self.post("confirm", token=reset.json["token"], consent=True).status_code, 200)
        self.assertFalse(overrides.load(self.state.overrides_path).room_lights)
        self.state.recognizer.reload.assert_not_called()
        self.state.hass.call_service.assert_not_called()

    def test_chat_proposal_and_one_shot_clarification(self):
        reply = self.post("chat", revision=0, text="Quando dico sala intendo Luce salone").json
        self.assertEqual(reply["preview"]["target"], SALONE)
        self.assertEqual(reply["preview"]["previous_target"], SALONE)
        self.post("cancel", token=reply["token"])
        self.assertEqual(self.post("confirm", token=reply["token"], consent=True).status_code, 409)
        self.assertFalse(self.state.overrides_path.exists())
        pending = self.post("chat", revision=0, text="Quando dico ristoro").json
        request = dict(revision=0, text="Luce veranda", context=pending["context"])
        change = self.post("chat", **request).json
        self.assertEqual(change["preview"]["previous_target"], KITCHEN)
        self.assertEqual(change["preview"]["target"], VERANDA)
        self.assertEqual(self.post("chat", **request).status_code, 409)
        self.assertEqual(self.post("confirm", token=change["token"], consent=True).status_code, 200)
        self.assertEqual(rl.match(self.state, "Accendi ristoro")[1].target, VERANDA)
        self.state.hass.call_service.assert_not_called()

    def test_replaced_device_with_same_name_and_entity_id_needs_new_preview(self):
        ticket = self.post("propose", **{**self.params, "target": KITCHEN}).json["token"]
        fresh = deepcopy(self.state.hass_info)
        for inventory in (fresh.entities, fresh.catalog_entities):
            inventory[KITCHEN].device_id = "replacement"
        self.state.hass.get_home_info.side_effect = lambda: fresh
        self.assertEqual(self.post("confirm", token=ticket, consent=True).status_code, 409)
        self.assertFalse(self.state.overrides_path.exists())

    def test_stale_catalog_and_save_failure_are_safe(self):
        ticket = self.post("propose", **self.params).json["token"]
        fresh = deepcopy(self.state.hass_info)
        del fresh.entities[VERANDA]
        self.state.hass.get_home_info.side_effect = lambda: fresh
        self.assertEqual(self.post("confirm", token=ticket, consent=True).status_code, 409)
        self.state.hass.get_home_info.side_effect = lambda: deepcopy(self.state.hass_info)
        ticket = self.post("propose", **self.params).json["token"]
        with patch("overrides.save", side_effect=OSError):
            self.assertEqual(self.post("confirm", token=ticket, consent=True).status_code, 502)
        self.assertFalse(self.state.overrides.room_lights)
        self.assertFalse(self.state.overrides_path.exists())
        self.state.hass.call_service.assert_not_called()

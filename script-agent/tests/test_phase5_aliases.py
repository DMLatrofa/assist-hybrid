"""Simulated Phase 5 flows. No HA or provider connections."""
import asyncio
import copy
import json
import re
from unittest.mock import patch
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import alias_admin as aa
from const import AppState
from conversation import ConversationCoordinator
from hass_api import HomeAssistantInfo, Tool
from models import Entity, Area, Floor
from overrides import Overrides, load
from web_server import make_web_server


class Recognizer:
    ready = True

    def reload(self, tools):
        pass

    def get_tool_calls(self, text, language):
        action = "off" if "spegni" in text else "on"
        target = ("Corridoio" if "Corridoio" in text else
                  "scrivania" if "scrivania" in text else "Studio")
        return [("light", {"target": target, "action": action})], ""


class AliasTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.pool = ThreadPoolExecutor(max_workers=1)
        group = Entity("light.corridoio", "Corridoio", platform="group",
                       attributes={"entity_id": ["light.a", "light.b"]})
        a, b = Entity("light.a", "A"), Entity("light.b", "B")
        studio = Entity("light.studio", "Studio", device_id="desk", area_id="office")
        hidden = Entity("light.hidden", "Nascosta", platform="demo")
        info = HomeAssistantInfo({}, {e.entity_id: e for e in (group, a, b, studio)},
                                 {"office": Area("office", "Ufficio", floor_id="up")},
                                 {"up": Floor("up", "Sopra")},
                                 catalog_entities={e.entity_id: e for e in (group, a, b, studio, hidden)},
                                 device_names={"desk": "PC"})
        tool = Tool("light", {"type": "function", "function": {"name": "light",
                    "parameters": {"type": "object", "properties": {
                        "target": {"type": "string"}, "action": {"type": "string"}},
                        "required": ["target", "action"]}}},
                    name_map={"target": {"Studio": ["light.studio"], "Corridoio": ["light.corridoio"],
                                         "A": ["light.a"], "B": ["light.b"]}},
                    field_kinds={"target": "entity"},
                    field_targets={"target": ["light.studio", "light.corridoio", "light.a", "light.b"]},
                    exposed=True, intent_actions={"on": {"action": "on"}, "off": {"action": "off"}})
        self.hass = SimpleNamespace(call_service=AsyncMock(), observed_states=AsyncMock(
            side_effect=[{"light.studio": "off"}, {"light.studio": "on"}]))
        self.state = AppState(self.hass, info, {"light": tool}, Recognizer(), self.pool,
                              all_tools=[tool], overrides=Overrides(),
                              overrides_path=Path(self.temp.name) / "overrides.yaml")
        self.state.set_home_info(info)
        self.hass.get_home_info = AsyncMock(side_effect=lambda: copy.deepcopy(self.state.hass_info))
        self.client = make_web_server(self.state, Path(__file__).parents[1] / "src/benchmark.yaml").test_client()
        page = self.client.get("/alias").get_data(as_text=True)
        self.csrf = re.search(r'name="alias-csrf" content="([^"]+)"', page).group(1)
        self.poll = patch("alias_web.OBSERVATION_SECONDS", 0)
        self.poll.start()

    def tearDown(self):
        self.poll.stop()
        self.pool.shutdown()
        self.temp.cleanup()

    def post(self, url, data):
        return self.client.post("/alias" + url, json=data, headers={"X-Admin-CSRF": self.csrf})

    def propose(self, kind="entity", key="light.studio", names=None, destination="agent"):
        return self.post("/propose", {"changes": [{"kind": kind, "id": key,
                         "names": names or ["scrivania"], "destination": destination}]})

    def test_access_boundary_and_csrf(self):
        external = {"REMOTE_ADDR": "192.168.1.50"}
        self.assertEqual(self.client.get("/alias", environ_overrides=external).status_code, 401)
        self.assertEqual(self.client.get("/alias/catalog", environ_overrides=external,
            headers={"X-Ingress-Path": "/api/hassio_ingress/fake"}).status_code, 401)
        self.assertEqual(self.client.get("/alias", base_url="http://evil.example").status_code, 401)
        self.assertEqual(self.client.post("/alias/propose", json={}).status_code, 403)
        self.assertEqual(self.client.post("/alias/propose", json={}, headers={
            "X-Admin-CSRF": self.csrf, "Origin": "https://evil.example"}).status_code, 403)
        self.assertEqual(self.client.get("/alias", environ_overrides={"REMOTE_ADDR": "172.30.32.2"},
            headers={"X-Ingress-Path": "/api/hassio_ingress/test_token"}).status_code, 200)
        self.assertEqual(self.client.get("/alias", environ_overrides={"REMOTE_ADDR": "172.30.32.2"}).status_code, 401)

    def test_explicit_admin_token_and_ingress_prefix(self):
        token = "a" * 40
        with patch.dict("os.environ", {"SCRIPT_AGENT_ADMIN_TOKEN": token}):
            client = make_web_server(self.state, Path(__file__).parents[1] / "src/benchmark.yaml").test_client()
        remote = {"REMOTE_ADDR": "192.168.1.50"}
        self.assertEqual(client.get("/alias", environ_overrides=remote,
            headers={"Authorization": "Bearer " + token}).status_code, 200)
        self.assertEqual(client.get("/alias", environ_overrides=remote,
            headers={"Authorization": "Bearer wrong"}).status_code, 401)
        self.assertEqual(self.client.get("/alias", environ_overrides={"REMOTE_ADDR": "172.30.32.2"},
            headers={"X-Forwarded-Prefix": "/api/hassio_ingress/test_token"}).status_code, 200)

    def test_poll_waits_for_delayed_group_and_restore_requires_uniform_transition(self):
        from alias_web import observed_change
        self.assertFalse(observed_change(["a", "b"], {"a": "off", "b": "on"},
                                         {"a": "on", "b": "off"}))
        self.assertFalse(observed_change(["a"], {"a": "off"}, {"a": "unavailable"}))
        self.hass.observed_states.side_effect = [
            {"light.studio": "off"}, {"light.studio": "off"}, {"light.studio": "on"}]
        preview = self.post("/test/preview", {"kind": "entity", "id": "light.studio",
                            "alias": "Studio", "command": "accendi Studio"})
        with patch("alias_web.OBSERVATION_SECONDS", 1), patch("alias_web.time.sleep"):
            result = self.post("/test/run", {"token": preview.json["token"], "consent": True})
        self.assertEqual(result.json["after"]["light.studio"], "on")
        self.assertEqual(self.hass.observed_states.await_count, 3)

    def test_malformed_requests_do_not_raise(self):
        for endpoint in ("/propose", "/confirm", "/cancel", "/undo", "/test/preview",
                         "/test/run", "/test/skip", "/test/confirm", "/chat"):
            response = self.client.post("/alias" + endpoint, json=[1, 2],
                                        headers={"X-Admin-CSRF": self.csrf})
            self.assertNotEqual(response.status_code, 500, endpoint)
            response = self.post(endpoint, {"token": [], "kind": [], "id": [], "changes": [
                {"kind": [], "id": [], "names": ["x"]}]})
            self.assertNotEqual(response.status_code, 500, endpoint)

    def test_timeout_cancels_scheduled_coroutine(self):
        import concurrent.futures
        from unittest.mock import Mock
        future = Mock()
        future.result.side_effect = concurrent.futures.TimeoutError()
        def schedule(coro, loop):
            coro.close()
            return future
        preview = self.post("/test/preview", {"kind": "entity", "id": "light.studio",
                            "alias": "Studio", "command": "accendi Studio"})
        self.state.loop = Mock()
        self.state.loop.is_running.return_value = True
        with patch("alias_web.asyncio.run_coroutine_threadsafe", side_effect=schedule):
            response = self.post("/test/run", {"token": preview.json["token"], "consent": True})
        self.assertEqual(response.status_code, 502)
        future.cancel.assert_called_once()
        self.hass.call_service.assert_not_called()

    def test_rebuild_deduplicates_device_and_entity_labels(self):
        self.state.hass_info.device_names["desk"] = "Studio"
        tools = aa.rebuild_tools(self.state.hass_info, self.state.all_tools, self.state.overrides.names)
        self.assertEqual(tools[0].name_map["target"]["Studio"], ["light.studio"])

    def test_chat_add_checks_new_collisions_only(self):
        self.state.hass_info.device_names["desk"] = "Studio"
        def append(key, name):
            return dict(kind="entity", id=key, names=[name], destination="agent")

        change = append("light.studio", "scrivania")
        changes = aa.make_proposal(self.state, [change], from_chat=True)["changes"]
        self.assertEqual(changes[0]["collisions"], [])
        conflict = aa.make_proposal(self.state, [append("light.studio", "A")], from_chat=True)
        self.assertEqual(conflict["changes"][0]["collisions"], [{"id": "light.a", "names": ["a"]}])
        pair = aa.make_proposal(self.state, [change, append("light.b", "Scrivania")], from_chat=True)
        for item in pair["changes"]:
            self.assertEqual(item["collisions"][0]["names"], ["scrivania"])

    def test_catalog_exposure_and_relations(self):
        hidden = self.client.get("/alias/catalog?kind=entity&id=light.hidden").json
        self.assertFalse(hidden["exposed"])
        self.assertNotIn("light.hidden", self.state.hass_info.entities)
        group = self.client.get("/alias/catalog?kind=entity&id=light.corridoio").json
        self.assertEqual(group["members"], ["light.a", "light.b"])
        self.assertEqual(self.client.get("/alias/catalog?q=Nascosta").json[0]["id"], "light.hidden")
        self.assertIn(b"Editor manuale", self.client.get("/alias").data)
        self.assertEqual(self.post("/chat", {"text": "ciao"}).status_code, 503)
        self.hass.call_service.assert_not_called()

    def test_preview_consent_undo_preserves_other_settings(self):
        self.state.overrides.max_tokens = 123
        self.state.overrides.names.device["desk"] = ["computer"]
        response = self.propose()
        token = response.json["token"]
        self.assertEqual(self.post("/confirm", {"token": token}).status_code, 400)
        saved = self.post("/confirm", {"token": token, "consent": True})
        self.assertEqual(saved.status_code, 200, saved.json)
        self.assertEqual(self.state.overrides.names.by_kind["entity"]["light.studio"], ["scrivania"])
        self.assertEqual(self.state.overrides.names.device["desk"], ["computer"])
        self.assertEqual(load(self.state.overrides_path).max_tokens, 123)
        undo = self.post("/undo", {"token": saved.json["undo_token"], "consent": True})
        self.assertEqual(undo.status_code, 200)
        undone = self.post("/confirm", {"token": undo.json["token"], "consent": True})
        self.assertEqual(undone.status_code, 200, undone.json)
        self.assertNotIn("light.studio", self.state.overrides.names.by_kind["entity"])
        self.hass.call_service.assert_not_called()

    def test_collision_stale_cancel_and_devices(self):
        collision = self.propose(names=["A"]).json
        self.assertTrue(collision["proposal"]["changes"][0]["collisions"])
        self.assertEqual(self.post("/confirm", {"token": collision["token"], "consent": True}).status_code, 409)
        token = self.propose().json["token"]
        self.state.configuration_revision += 1
        self.assertEqual(self.post("/confirm", {"token": token, "consent": True}).status_code, 409)
        token = self.propose().json["token"]
        self.post("/cancel", {"token": token})
        self.assertEqual(self.post("/confirm", {"token": token, "consent": True}).status_code, 409)
        self.assertEqual(self.propose("device", "desk", ["PC nuovo"], "ha").status_code, 400)
        token = self.propose("device", "desk", ["PC nuovo"]).json["token"]
        self.assertEqual(self.post("/confirm", {"token": token, "consent": True}).status_code, 200)
        self.assertEqual(self.state.overrides.names.device["desk"], ["PC nuovo"])

    def test_manual_offline_and_unexposed_remains_unexposed(self):
        result = self.client.post("/names", headers={"X-Admin-CSRF": self.csrf}, json={"names": {"entity": {
            "light.hidden": ["segreta"], "light.studio": ["scrivania"]}, "area": {}, "floor": {}}})
        self.assertEqual(result.status_code, 200, result.json)
        self.assertNotIn("light.hidden", self.state.hass_info.entities)
        self.assertNotIn("segreta", self.state.tools["light"].name_map["target"])
        self.assertEqual(self.state.overrides.names.by_kind["entity"]["light.hidden"], ["segreta"])

    def test_physical_consent_confirmation_and_invalidation(self):
        response = self.post("/test/preview", {"kind": "entity", "id": "light.studio",
                             "alias": "Studio", "command": "accendi Studio"})
        self.assertEqual(response.status_code, 200, response.json)
        self.hass.call_service.assert_not_called()
        token = response.json["token"]
        self.assertEqual(self.post("/test/run", {"token": token}).status_code, 400)
        result = self.post("/test/run", {"token": token, "consent": True})
        self.assertEqual(result.status_code, 200, result.json)
        self.hass.call_service.assert_awaited_once()
        verified = self.post("/test/confirm", {"token": result.json["token"], "result": "correct"})
        self.assertEqual(verified.json["status"], aa.VERIFIED)
        self.assertEqual(verified.json["restore"], "spegnere")
        self.assertEqual(load(self.state.overrides_path).alias_verifications,
                         self.state.overrides.alias_verifications)
        token = self.propose().json["token"]
        self.assertEqual(self.post("/confirm", {"token": token, "consent": True}).status_code, 200)
        self.assertTrue(all(r["status"] == aa.PENDING for r in self.state.overrides.alias_verifications.values()))

    def test_expected_action_blocks_changed_tool_or_variables(self):
        coordinator = ConversationCoordinator(self.state)
        async def execute():
            task = asyncio.create_task(coordinator.handle("s", "accendi Studio", "it",
                expected_action=[{"script": "script.other", "variables": {"target": "light.studio"}}]))
            while not task.done():
                await asyncio.wait({task}, timeout=0.01)
            return task.result()
        plan = asyncio.run(execute())
        self.assertEqual(plan.kind, "error")
        self.hass.call_service.assert_not_called()

    def test_web_alias_cannot_take_over_default_or_custom_room_shortcuts(self):
        self.state.overrides.scripts.enabled.add("script_agent_luci_singole")
        self.state.overrides.room_lights["office"] = {"aliases": ["angolo creativo"], "target": "light.studio"}
        for name, area in (("camera", "camera_da_letto"), ("luce nella camera", "camera_da_letto"),
                           ("angolo creativo", "office")):
            proposed = self.propose(names=[name])
            self.assertEqual(proposed.status_code, 200, proposed.json)
            self.assertEqual(proposed.json["proposal"]["changes"][0]["collisions"],
                             [{"id": area, "names": [name]}])
            saved = self.post("/confirm", {"token": proposed.json["token"], "consent": True})
            self.assertEqual(saved.status_code, 409, saved.json)
        self.assertFalse(self.state.overrides_path.exists())

    def test_web_capture_rejects_replaced_light_even_when_id_and_name_match(self):
        key = ("entity", "light.studio")
        original = self.state.hass_info
        aa.record_verification(self.state, self.state.overrides, aa.catalog(self.state), key, "Studio", aa.VERIFIED)
        for changes in ({"device_id": "other-device"}, {"area_id": "other-room"},
                        {"platform": "group", "attributes": {"entity_id": ["light.a", "light.b"]}}):
            with self.subTest(changes=changes):
                fresh = copy.deepcopy(original)
                for field, value in changes.items():
                    setattr(fresh.entities[key[1]], field, value)
                self.hass.get_home_info.side_effect = lambda: fresh
                preview = self.post("/test/preview", {"kind": key[0], "id": key[1],
                                    "alias": "Studio", "command": "accendi Studio"})
                self.assertEqual(preview.status_code, 200, preview.json)
                result = self.post("/test/run", {"token": preview.json["token"], "consent": True})
                self.assertEqual(result.status_code, 409, result.json)
                check = SimpleNamespace(hass_info=fresh, overrides=self.state.overrides)
                self.assertEqual(aa.verification(check, aa.catalog(check), key, "Studio")["status"], aa.PENDING)
        self.hass.call_service.assert_not_called()
        self.hass.observed_states.assert_not_called()

    def test_group_scope_and_inconclusive(self):
        rows = aa.catalog(self.state)
        key = ("entity", "light.corridoio")
        self.assertEqual(aa.scope(rows, key), ["light.a", "light.b"])
        candidate = copy.deepcopy(self.state.overrides)
        aa.record_verification(self.state, candidate, rows, key, "Corridoio", aa.VERIFIED)
        self.state.overrides = candidate
        self.state.hass_info.entities["light.corridoio"].attributes["entity_id"] = ["light.a"]
        aa.invalidate_verifications(candidate, self.state.hass_info)
        self.assertEqual(next(iter(candidate.alias_verifications.values()))["status"], aa.PENDING)
        self.state.hass_info.entities["light.corridoio"].attributes["entity_id"] = ["light.a", "light.b"]
        self.assertEqual(aa.verification(self.state, aa.catalog(self.state), key, "Corridoio")["status"], aa.PENDING)

    def test_shared_registry_requires_consent_and_rereads(self):
        registry = copy.deepcopy(self.state.hass_info)
        async def update(kind, key, aliases):
            self.assertEqual(kind, "entity")
            registry.entities[key].aliases = list(aliases)
            registry.catalog_entities[key].aliases = list(aliases)
        self.hass.set_registry_aliases = AsyncMock(side_effect=update)
        self.hass.get_home_info = AsyncMock(side_effect=lambda: copy.deepcopy(registry))
        self.hass.get_script_tools = AsyncMock(side_effect=lambda info, names: copy.deepcopy(self.state.all_tools))
        proposal = self.propose(names=["Studio", "scrivania"], destination="ha").json
        self.hass.set_registry_aliases.assert_not_called()
        saved = self.post("/confirm", {"token": proposal["token"], "consent": True})
        self.assertEqual(saved.status_code, 200, saved.json)
        self.hass.set_registry_aliases.assert_awaited_once_with("entity", "light.studio", ["scrivania"])
        self.assertIn("scrivania", list(self.state.hass_info.entities["light.studio"].names))
        self.assertNotIn("light.studio", self.state.overrides.names.by_kind["entity"])
        self.hass.call_service.assert_not_called()

    def test_group_test_one_call_partial_observation_stays_pending(self):
        self.hass.observed_states.side_effect = [
            {"light.a": "off", "light.b": "off"}, {"light.a": "on", "light.b": "off"}]
        preview = self.post("/test/preview", {"kind": "entity", "id": "light.corridoio",
                            "alias": "Corridoio", "command": "accendi Corridoio"})
        self.assertEqual(preview.status_code, 200, preview.json)
        self.assertEqual(preview.json["members"], ["light.a", "light.b"])
        self.hass.call_service.assert_not_called()
        run = self.post("/test/run", {"token": preview.json["token"], "consent": True})
        self.assertEqual(run.status_code, 200, run.json)
        self.hass.call_service.assert_awaited_once()
        result = self.post("/test/confirm", {"token": run.json["token"], "result": "correct"})
        self.assertEqual(result.json["status"], aa.PENDING)

    def test_changed_group_blocks_dispatch(self):
        preview = self.post("/test/preview", {"kind": "entity", "id": "light.corridoio",
                            "alias": "Corridoio", "command": "accendi Corridoio"})
        fresh = copy.deepcopy(self.state.hass_info)
        fresh.entities["light.corridoio"].attributes["entity_id"] = ["light.a"]
        self.hass.get_home_info = AsyncMock(return_value=fresh)
        result = self.post("/test/run", {"token": preview.json["token"], "consent": True})
        self.assertEqual(result.status_code, 409)
        self.hass.call_service.assert_not_called()

    def test_wrong_and_skipped_tests_never_mark_verified(self):
        self.hass.observed_states.side_effect = [
            {"light.studio": "on"}, {"light.studio": "on"}]
        preview = self.post("/test/preview", {"kind": "entity", "id": "light.studio",
                            "alias": "Studio", "command": "accendi Studio"})
        self.hass.call_service.assert_not_called()
        run = self.post("/test/run", {"token": preview.json["token"], "consent": True})
        result = self.post("/test/confirm", {"token": run.json["token"], "result": "wrong"})
        self.assertEqual(result.json["status"], aa.FIX)
        self.assertIsNone(result.json["restore"])

    def test_chat_read_only_and_proposal(self):
        class Provider:
            def __init__(self):
                self.calls = []
            def _request(inner, messages, tools):
                inner.calls.append(copy.deepcopy(messages))
                if len(inner.calls) == 1:
                    return {"tool_calls": [{"id": "1", "function": {"name": "search",
                        "arguments": json.dumps({"query": "Studio"})}}]}
                return {"tool_calls": [{"id": "2", "function": {"name": "propose",
                    "arguments": json.dumps({"changes": [{"kind": "entity", "id": "light.studio",
                        "names": ["scrivania"], "destination": "agent"}]})}}]}
        provider = Provider()
        self.state.chat_router = SimpleNamespace(primary=provider)
        response = self.post("/chat", {"text": "Chiama scrivania Studio"})
        self.assertEqual(response.status_code, 200, response.json)
        self.assertIn("proposal", response.json)
        change = response.json["proposal"]["changes"][0]
        self.assertEqual(change["before"], ["Studio"])
        self.assertEqual(change["after"], ["Studio", "scrivania"])
        self.assertFalse(self.state.overrides.names.by_kind["entity"])
        self.assertTrue(any(m["role"] == "tool" for m in provider.calls[-1]))
        self.hass.call_service.assert_not_called()

    def test_chat_add_preserves_names_in_the_selected_destination(self):
        key = "light.studio"
        self.state.hass_info.entities[key].aliases = ["Lampada"]
        self.state.overrides.names.set_names("entity", key, ["Solo locale"])

        def propose(destination, names, **options):
            change = dict(kind="entity", id=key, names=names, destination=destination, **options)
            provider = SimpleNamespace(_request=lambda *_: {"tool_calls": [
                {"id": "p", "function": {"name": "propose",
                 "arguments": json.dumps({"changes": [change]})}}]})
            _, proposal = aa.admin_chat(self.state, provider, "Aggiungi scrivania", [])
            return proposal["changes"][0]["after"]

        self.assertEqual(propose("agent", ["solo locale", "scrivania"]),
                         ["Solo locale", "scrivania"])
        self.assertEqual(propose("ha", ["scrivania"]), ["Studio", "Lampada", "scrivania"])
        self.assertEqual(propose("agent", ["scrivania"], operation="replace"), ["scrivania"])
        with self.assertRaises(ValueError):
            propose("agent", ["scrivania"], operation="unknown")
        # Manual editing still specifies the complete list.
        self.assertEqual(self.propose().json["proposal"]["changes"][0]["after"], ["scrivania"])
        self.hass.call_service.assert_not_called()


if __name__ == "__main__":
    unittest.main()

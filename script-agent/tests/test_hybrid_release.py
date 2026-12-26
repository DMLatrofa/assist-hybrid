"""Regression checks for the combined voice and alias service."""

import json
import os
import runpy
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import alias_admin
import test_phase5_aliases
from conversation import ConversationCoordinator
from test_conversation import fixture
import web_security


class HybridMergeTests(unittest.TestCase):
    def setUp(self):
        helper = Path(__file__).parents[2] / "tools/phase6/merge_trials.py"
        self.merge = runpy.run_path(str(helper))["merge"]
        self.phone = {"scripts": {"enabled": ["temperature"], "disabled": ["radio"],
                                  "actions": {"temperature": {"set": {}}}}}
        self.editor = {"names": {"entity": {"light.a": ["desk"]}},
                       "alias_verifications": {"one": {"alias": "desk"}},
                       "scripts": {"enabled": ["desk"], "disabled": ["temperature", "valve"],
                                   "actions": {"desk": {"on": {"action": "on"}}}}}

    def test_merge_requires_exact_approval_and_preserves_alias_status(self):
        combined = self.merge(self.phone, self.editor, {"temperature", "desk"})
        self.assertEqual(combined["scripts"]["disabled"], ["radio", "valve"])
        self.assertEqual(combined["scripts"]["enabled"], ["desk", "temperature"])
        self.assertEqual(set(combined["scripts"]["actions"]), {"temperature", "desk"})
        self.assertEqual(combined["alias_verifications"], self.editor["alias_verifications"])
        self.assertEqual(combined["names"], self.editor["names"])
        for selected in ({"desk"}, {"desk", "temperature", "radio"}):
            with self.assertRaises(ValueError):
                self.merge(self.phone, self.editor, selected)

    def test_conflicts_and_unrelated_settings_stop_the_merge(self):
        for conflict in ({"names": {"entity": {"light.a": ["other"]}}},
                         {"settings": {"max_tokens": 123}},
                         {"scripts": {"enabled": ["temperature"], "actions": {"desk": {}}}}):
            with self.assertRaises(ValueError):
                self.merge({**self.phone, **conflict}, self.editor, {"temperature", "desk"})


class HybridAliasTests(unittest.TestCase):
    def setUp(self):
        self.fx = test_phase5_aliases.AliasTests()
        self.fx.setUp()
        self.addCleanup(self.fx.tearDown)
        self.state = self.fx.state
        self.state.chat_router = Mock()

    def test_explicit_scope_and_invalid_policy(self):
        path = self.state.overrides_path.with_name("alias-chat.json")
        self.assertIsNone(alias_admin.read_chat_scope(path))
        path.write_text('["entity:light.studio", "area:office"]')
        self.assertEqual(alias_admin.read_chat_scope(path),
                         {("entity", "light.studio"), ("area", "office")})
        for value in ("[]", "false", "{}", "bad", '["entity:"]', '["other:key"]'):
            path.write_text(value)
            self.assertEqual(alias_admin.read_chat_scope(path), frozenset())

    def test_denied_chat_never_calls_provider_and_manual_editor_remains(self):
        self.state.alias_chat_scope = frozenset()
        self.assertEqual(self.fx.post("/chat", {"text": "ciao"}).status_code, 503)
        self.assertNotIn(b'<form id="chat-form"', self.fx.client.get("/alias").data)
        self.state.chat_router.primary._request.assert_not_called()
        self.assertEqual(self.fx.propose().status_code, 200)

    def test_restricted_tools_strip_relations_and_block_unlisted_proposals(self):
        self.state.alias_chat_scope = {("entity", "light.studio"), ("entity", "light.corridoio"),
                                       ("area", "office"), ("entity", "light.a")}
        def call(name, **args):
            return {"id":name, "function":{"name":name, "arguments":json.dumps(args)}}
        provider = self.state.chat_router.primary
        provider._request.side_effect = [
            {"tool_calls": [call("search", query="studio"),
                            call("detail", kind="entity", id="light.corridoio"),
                            call("detail", kind="entity", id="light.hidden"),
                            call("detail", kind="area", id="office")]},
            {"tool_calls": [call("propose", changes=[
                {"kind":"entity","id":"light.b","names":["Fuori"]}])]}]
        self.assertEqual(self.fx.post("/chat", {"text":"Prova"}).status_code, 502)
        messages = provider._request.call_args.args[0]
        results = [json.loads(m["content"]) for m in messages if m["role"] == "tool"]
        self.assertEqual(results[0][0]["area"], "office")
        self.assertIsNone(results[0][0].get("device"))
        self.assertEqual(results[1]["members"], ["light.a"])
        self.assertIn("error", results[2])
        self.assertIsNone(results[3].get("floor"))
        self.fx.hass.call_service.assert_not_called()


class HybridHistoryTests(unittest.IsolatedAsyncioTestCase):
    async def test_only_chat_turns_are_sent_to_the_conversational_provider(self):
        state = fixture()
        self.addCleanup(state.llama_executor.shutdown)
        state.chat_router = Mock()
        state.chat_router.chat.return_value = "Riso e brodo."
        coordinator = ConversationCoordinator(state)
        home = await coordinator.handle("a", "accendi studio", "it", dry_run=True)
        self.assertEqual(home.kind, "action")
        query = "Come si prepara un risotto?"
        first = await coordinator.handle("a", query, "it", dry_run=True)
        self.assertEqual(first.source, "chat")
        state.chat_router.chat.assert_called_with(query, [])
        await coordinator.handle("a", "E per 4 persone?", "it", dry_run=True)
        state.chat_router.chat.assert_called_with("E per 4 persone?", [
            {"user": query, "assistant": "Riso e brodo.", "kind": "chat"}])
        await coordinator.handle("b", query, "it", dry_run=True)
        state.chat_router.chat.assert_called_with(query, [])
        state.hass.call_service.assert_not_called()


class HybridAdminTests(unittest.TestCase):
    @patch.dict(os.environ, {}, clear=True)
    def test_existing_installations_can_use_a_private_adjacent_token(self):
        with tempfile.TemporaryDirectory() as directory:
            config = Path(directory) / "providers.json"
            self.assertEqual(web_security.admin_token_for(config), "")
            token = config.with_name("admin-token")
            token.write_text("x" * 40 + "\n", encoding="utf-8")
            token.chmod(0o600)
            self.assertEqual(web_security.admin_token_for(config), "x" * 40)
            token.write_text("", encoding="utf-8")
            with self.assertRaises(ValueError):
                web_security.admin_token_for(config)
            os.environ["SCRIPT_AGENT_ADMIN_TOKEN"] = "y" * 40
            self.assertEqual(web_security.admin_token_for(config), "y" * 40)

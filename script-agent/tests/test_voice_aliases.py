"""Exercise real Wyoming turns and local alias persistence, without external services."""
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import AsyncMock, Mock, patch

from wyoming.asr import Transcript
from wyoming.handle import Handled

import alias_admin
import overrides
from const import AppState
from conversation import ConversationCoordinator, live_coordinator
from hass_api import HomeAssistant, HomeAssistantInfo, Tool
from intent_server import ScriptAgentEventHandler
from models import Area, Entity


DEFINITION = 'Quando dico «luce a destra», intendo scrivania.'
UNKNOWN_DESTINATION = "Quando dico lampada laterale intendo quella esterna."


class VoiceFixture:
    def setup_voice(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name) / "overrides.yaml"
        pool = ThreadPoolExecutor(max_workers=1)
        self.addCleanup(pool.shutdown)
        desk = Entity("light.desk", "Lampada PC", area_id="office")
        other = Entity("light.other", "Piantana")
        hidden = Entity("light.hidden", "Nascosta")
        info = HomeAssistantInfo({}, {e.entity_id: e for e in (desk, other)},
                                 {"office": Area("office", "Studio")}, {},
                                 catalog_entities={e.entity_id: e for e in (desk, other, hidden)})
        tool = Tool("lights", {"type": "function", "function": {"name": "lights", "parameters": {
            "type": "object", "properties": {"target": {"type": "string"},
            "action": {"type": "string","enum": ["on","off"]}}, "required": ["target","action"]}}},
            field_kinds={"target": "entity"}, field_targets={"target": list(info.entities)}, exposed=True)
        config = overrides.Overrides()
        config.names.set_names("entity", "light.desk", ["scrivania"])
        config.scripts.actions = {"lights": {"on": {"action": "on"}, "off": {"action": "off"}}}
        config.scripts.domains = {"lights": {"light"}}
        tools = alias_admin.rebuild_tools(info, [tool], config.names)
        config.scripts.configure_actions(tools)
        overrides.save(self.path, config)
        self.original = self.path.read_bytes()
        hass = HomeAssistant("unused")
        hass._registry_command = AsyncMock(return_value=True)
        hass.call_service = AsyncMock()
        hass.get_satellite_info = AsyncMock(return_value=None)
        recognizer = Mock(ready=True)
        recognizer.get_tool_calls_with_history.return_value = ([], "")
        self.state = AppState(hass, info, {"lights": tools[0]}, recognizer, pool,
                              all_tools=tools, overrides=config, overrides_path=self.path)
        self.state.set_home_info(info)
        self.state.alias_chat_scope = frozenset()
        self.seq = 0


class VoiceAliasTests(VoiceFixture, unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.setup_voice()

    async def send(self, text, session="phone", *, grant=True, turn=None, device=""):
        self.seq += 1
        ctx = {"conversation_id":session, "turn_id":turn or f"turn-{self.seq}"}
        if device:
            ctx["device_id"] = device
        if grant:
            ctx["alias_grant"] = f"{self.seq:043d}"
        else:
            ctx.update(user_id="not-proof", is_admin=True, is_owner=True)
        handler = object.__new__(ScriptAgentEventHandler)
        handler.state = self.state
        handler.write_event = AsyncMock()
        await handler._handle_event(Transcript(text,language="it",context=ctx).event())
        event = handler.write_event.await_args.args[0]
        self.assertTrue(Handled.is_type(event.type))
        reply = Handled.from_event(event)
        self.assertNotIn("alias_grant", reply.context)
        return reply

    def unchanged(self):
        self.assertEqual(self.original, self.path.read_bytes())
        self.assertEqual(self.state.overrides.names.by_kind["entity"]["light.desk"], ["scrivania"])
        self.state.hass.call_service.assert_not_called()

    async def test_real_request_without_validated_admin_fails_closed(self):
        for result in (False, None, {"verified": True}):
            self.state.hass._registry_command.return_value = result
            response = await self.send(DEFINITION)
            self.assertFalse(response.continue_conversation)
            self.assertIn("amministratore", response.text.lower())
        self.state.hass._registry_command.side_effect = TimeoutError()
        self.assertFalse((await self.send(DEFINITION)).continue_conversation)
        self.assertFalse((await self.send(DEFINITION, grant=False)).continue_conversation)
        self.state.recognizer.get_tool_calls_with_history.assert_not_called()
        self.unchanged()

    async def test_admin_confirms_once_keeps_old_name_and_can_use_new_name(self):
        reply = await self.send(DEFINITION, turn="first")
        self.assertTrue(reply.continue_conversation)
        self.assertIs(reply.context["alias_question"], True)
        self.assertIn("luce a destra", reply.text.lower())
        self.assertIn("scrivania", reply.text.lower())
        self.unchanged()
        self.assertEqual(self.state.hass._registry_command.await_args.args[0], {
            "type":"script_agent_bridge/claim_alias", "account":"admin", "grant":"1".zfill(43),
            "conversation_id":"phone", "turn_id":"first", "text":DEFINITION, "device_id":"",
            "satellite_id":"", "confirm_turn":""})
        answer = await self.send("Sì.", turn="second")
        self.assertFalse(answer.continue_conversation)
        self.assertIn("salvat", answer.text.casefold())
        self.assertEqual(self.state.hass._registry_command.await_count, 2)
        self.assertEqual(self.state.hass._registry_command.await_args.args[0]["text"], "Sì.")
        self.assertEqual(self.state.hass._registry_command.await_args.args[0]["confirm_turn"], "first")
        self.assertEqual((await self.send("Sì.", turn="second")).text, answer.text)
        self.state.recognizer.reload.assert_called_once()
        self.state.hass.call_service.assert_not_called()
        self.state.recognizer.get_tool_calls_with_history.assert_not_called()
        saved = overrides.load(self.path)
        self.assertEqual(saved.names.by_kind["entity"]["light.desk"], ["scrivania","luce a destra"])
        rows = alias_admin.catalog(self.state)
        self.assertEqual(alias_admin.verification(self.state, rows, ("entity","light.desk"),
                                                 "luce a destra")["status"], alias_admin.PENDING)
        coord = ConversationCoordinator(self.state)
        for label in ("luce a destra", "la luce a destra", "scrivania"):
            plan = await coord.handle("fresh", "Accendi " + label, "it", dry_run=True)
            self.assertEqual(plan.targets, ("light.desk",), plan.issues)
        self.assertIn("già", (await self.send(DEFINITION)).text.lower())
        self.state.recognizer.reload.assert_called_once()

    async def test_alias_cannot_take_over_default_or_custom_room_shortcuts(self):
        self.state.overrides.scripts.enabled.add("script_agent_luci_singole")
        self.state.overrides.room_lights["office"] = {"aliases": ["angolo creativo"], "target": "light.desk"}
        for label in ("camera", "luce nella camera", "angolo creativo"):
            response = await self.send(f"Quando dico {label} intendo scrivania.", label)
            self.assertFalse(response.continue_conversation)
            self.assertIn("già usato", response.text)
        self.unchanged()

    async def test_missing_or_different_confirmation_never_saves(self):
        for answer in ("No","Annulla","Forse", "Sì?", "Sì, spegni tutto"):
            await self.send(DEFINITION, answer)
            self.assertFalse((await self.send(answer, answer)).continue_conversation)
            await self.send("Sì", answer)
            self.unchanged()
        await self.send(DEFINITION, "admin")
        await self.send("Sì", "somebody")
        self.unchanged()
        self.state.hass._registry_command.return_value = False
        await self.send("Sì", "admin")
        self.state.hass._registry_command.return_value = True
        await self.send("Sì", "admin")
        self.unchanged()
        await self.send(DEFINITION, device="phone-a")
        await self.send("Sì", device="phone-b")
        self.unchanged()
        await self.send(DEFINITION)
        await self.send("Sì", grant=False)
        self.unchanged()

    async def test_unknown_or_missing_destination_requires_a_name_then_a_new_confirmation(self):
        definitions = (UNKNOWN_DESTINATION, "Quando dico lampada laterale intendo")
        for index, definition in enumerate(definitions):
            with self.subTest(definition=definition):
                reply = await self.send(definition, "initial", turn=f"definition-{index}")
                self.assertTrue(reply.continue_conversation)
                self.assertIs(reply.context["alias_question"], True)
                self.assertIn("nome esatto", reply.text)
                self.assertIn("lampada laterale", reply.text)
                early_yes = await self.send("Sì", "initial")
                self.assertTrue(early_yes.continue_conversation)
                self.assertIn("nome esatto", early_yes.text)
                self.unchanged()

        proposal = await self.send("Scrivania.", "initial", turn="target")
        self.assertTrue(proposal.continue_conversation)
        self.assertIs(proposal.context["alias_question"], True)
        self.assertIn("lampada laterale", proposal.text)
        self.assertIn("Scrivania", proposal.text)
        self.assertNotEqual(self.state.hass._registry_command.await_args.args[0]["confirm_turn"], "")
        self.unchanged()
        answer = await self.send("Sì.", "initial")
        self.assertIn("salvat", answer.text)
        self.assertEqual(self.state.hass._registry_command.await_args.args[0]["confirm_turn"], "target")
        self.assertEqual(overrides.load(self.path).names.by_kind["entity"]["light.desk"],
                         ["scrivania", "lampada laterale"])
        self.state.recognizer.get_tool_calls_with_history.assert_not_called()
        self.state.hass.call_service.assert_not_called()

    async def test_destination_reply_requires_fresh_admin_and_same_configuration(self):
        for case in ("grant", "device", "revision", "expiry"):
            now = [0.]
            live_coordinator(self.state).store.clock = lambda: now[0]
            question = await self.send(UNKNOWN_DESTINATION, case, device="phone")
            self.assertTrue(question.continue_conversation, case)
            if case == "revision":
                self.state.configuration_revision += 1
            if case == "expiry":
                now[0] += 90
            response = await self.send("scrivania", case, grant=(case != "grant"),
                                       device="another" if case == "device" else "phone")
            self.assertFalse(response.continue_conversation, case)
            await self.send("Sì", case, device="phone")
            self.unchanged()
        self.state.recognizer.get_tool_calls_with_history.assert_not_called()

    async def test_only_a_complete_unqualified_command_interrupts_destination_question(self):
        for phrase in ("Sì, accendi scrivania", "Non accendere scrivania",
                       "Accendi scrivania, sì", "Accendi scrivania, non adesso"):
            await self.send(UNKNOWN_DESTINATION)
            response = await self.send(phrase)
            self.assertFalse(response.continue_conversation)
            self.unchanged()
        self.state.recognizer.get_tool_calls_with_history.assert_not_called()

        await self.send(UNKNOWN_DESTINATION)
        await self.send("Accendi scrivania")
        self.state.hass.call_service.assert_awaited_once()
        await self.send("Scrivania")
        await self.send("Sì")
        self.assertEqual(self.original, self.path.read_bytes())

    async def test_stale_catalog_future_and_expired_proposal(self):
        await self.send(DEFINITION)
        self.state.configuration_revision += 1
        await self.send("Sì")
        self.unchanged()
        await self.send(DEFINITION)
        self.state.hass_info.entities["light.other"].name = "Luce a destra"
        await self.send("Sì")
        self.unchanged()
        self.state.hass_info.entities["light.other"].name = "Piantana"
        now = [0.]
        self.state.conversation_coordinator.store.clock = lambda: now[0]
        await self.send(DEFINITION, "expiry")
        now[0] += 90
        await self.send("Sì", "expiry")
        self.unchanged()

    async def test_collisions_unexposed_invalid_and_ambiguous_never_call_a_model(self):
        for phrase in ("Quando dico studio intendo scrivania", "Quando dico piantana intendo scrivania",
                       "Quando dico nuova luce intendo nascosta", "Quando dico studio intendo sconosciuta",
                       "Quando dico accendi la luce intendo scrivania", "Quando dico luce in studio intendo scrivania"):
            reply = await self.send(phrase)
            self.assertFalse(reply.continue_conversation, phrase)
            self.unchanged()
        self.state.hass_info.catalog_entities["light.hidden"].name = "Scrivania"
        self.assertFalse((await self.send(DEFINITION)).continue_conversation)
        self.state.recognizer.get_tool_calls_with_history.assert_not_called()
        self.unchanged()

    async def test_existing_command_and_field_exclusions_survive_voice_edits(self):
        for alias in ("Piantana in studio", "interruttore destro", "forse destra"):
            result = await self.send(f"Quando dico {alias} intendo scrivania")
            self.assertFalse(result.continue_conversation, alias)
        self.state.hass_info.entities["light.other"].name = "La luce a destra"
        result = await self.send("Quando dico a destra intendo scrivania")
        self.assertFalse(result.continue_conversation)
        self.state.hass_info.entities["light.other"].name = "Piantana"
        self.state.overrides.names.set_field_names("lights", "target", {"light.desk": ["scrivania"]})
        self.assertFalse((await self.send(DEFINITION)).continue_conversation)
        self.unchanged()

    async def test_keep_overrides_for_temporarily_unavailable_entities(self):
        self.state.overrides.names.set_names("entity", "light.unavailable", ["Lume"])
        await self.send(DEFINITION)
        self.assertIn("salvat", (await self.send("Sì")).text.lower())
        self.assertEqual(overrides.load(self.path).names.by_kind["entity"]["light.unavailable"], ["Lume"])

    async def test_group_disclosure_and_changed_members_invalidate_consent(self):
        group = self.state.hass_info.entities["light.desk"]
        group.platform = "group"
        group.attributes["entity_id"] = ["light.left", "light.right"]
        question = await self.send(DEFINITION)
        self.assertIn("gruppo", question.text)
        self.assertIn("2 membri", question.text)
        group.attributes["entity_id"].append("light.third")
        self.assertNotIn("salvat", (await self.send("Sì")).text.lower())
        self.unchanged()

    async def test_dry_runs_never_persist_or_authorize_live_speech(self):
        coord = ConversationCoordinator(self.state)
        self.assertEqual((await coord.plan("web", DEFINITION, "it")).kind, "clarify")
        self.assertEqual((await coord.handle("web", DEFINITION, "it", dry_run=True)).kind, "clarify")
        result = await coord.handle("web","Sì","it", dry_run=True)
        self.assertIn("simula", result.text.lower())
        await coord.handle("web", DEFINITION, "it", dry_run=True)
        await coord.handle("web", "Sì", "it")
        self.unchanged()
        self.state.hass._registry_command.assert_not_called()
        self.state.recognizer.reload.assert_not_called()

    async def test_write_and_reload_failure_preserve_active_and_disk_names(self):
        for failure in ("storage","model"):
            await self.send(DEFINITION, failure)
            with patch("overrides.save",
                       side_effect=OSError("private failure")) if failure == "storage" else patch.object(
                           self.state.recognizer,"reload",side_effect=RuntimeError("private failure")):
                reply = await self.send("Sì",failure)
            self.assertNotIn("private",reply.text)
            self.assertNotIn("luce a destra",self.state.tools["lights"].name_map["target"])
            self.assertFalse(self.state.model_rebuilding.is_set())
            self.unchanged()

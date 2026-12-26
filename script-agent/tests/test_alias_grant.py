"""Exercise the Home Assistant bridge without importing Home Assistant."""

import asyncio
import importlib
import sys
import unittest
from contextlib import contextmanager
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

from wyoming.asr import Transcript
from wyoming.handle import Handled
from test_voice_aliases import DEFINITION, UNKNOWN_DESTINATION, VoiceFixture
from intent_server import ScriptAgentEventHandler

COMMAND = "script_agent_bridge/claim_alias"


class FakeIntentResponse:
    def __init__(self, *, language):
        self.speech = {}
        self.error = None

    def async_set_speech(self, text):
        self.speech = {"plain": {"speech": text}}

    def async_set_error(self, code, message):
        self.error = (code, message)


class AliasGrantTests(VoiceFixture, unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.commands = []
        self.transcripts = []
        self.on_transcript = AsyncMock()
        self.reply_context = {}
        self.lookup = AsyncMock(return_value=self.user())
        self.hass = SimpleNamespace(
            data={},
            auth=SimpleNamespace(async_get_user=self.lookup),
            config_entries=SimpleNamespace(async_forward_entry_setups=AsyncMock()),
        )
        self.entry = SimpleNamespace(entry_id="entry", data={"host": "test", "port": 1})
        self.session = SimpleNamespace(user_id="ha-user", conversation_id="actual-chat")
        bridge_path = (
            Path(__file__).resolve().parents[2] / "home-assistant/custom_components"
        )
        homeassistant = ModuleType("homeassistant")
        components = ModuleType("homeassistant.components")
        const = ModuleType("homeassistant.const")
        const.CONF_HOST, const.CONF_PORT, const.MATCH_ALL = "host", "port", "*"
        const.Platform = SimpleNamespace(STT="stt", CONVERSATION="conversation")
        helpers = ModuleType("homeassistant.helpers")
        schema = ModuleType("probatio")
        schema.Required = lambda field: field

        def websocket_command(fields):
            def decorate(handler):
                handler.fields = fields
                return handler
            return decorate

        def async_response(handler):
            handler.asynchronous = True
            return handler

        components.websocket_api = SimpleNamespace(
            websocket_command=websocket_command,
            async_response=async_response,
            async_register_command=lambda hass, handler: self.commands.append(
                (hass, handler)
            ),
        )
        components.conversation = SimpleNamespace(
            ConversationEntity=object,
            ConversationEntityFeature=SimpleNamespace(CONTROL=1),
            AssistantContent=SimpleNamespace,
            ConversationResult=SimpleNamespace,
            async_get_chat_log=lambda *args: self.chat_log(),
        )
        helpers.chat_session = SimpleNamespace(
            async_get_chat_session=lambda *args, **kwargs: self.chat_session()
        )
        helpers.intent = SimpleNamespace(
            IntentResponse=FakeIntentResponse,
            IntentResponseErrorCode=SimpleNamespace(
                FAILED_TO_HANDLE="failed", UNKNOWN="unknown"
            ),
        )

        fake_ha = patch.dict(
            sys.modules,
            {
                "homeassistant": homeassistant,
                "homeassistant.components": components,
                "homeassistant.const": const,
                "homeassistant.helpers": helpers,
                "probatio": schema,
            },
        )
        fake_ha.start()
        self.addCleanup(fake_ha.stop)
        fake_import = patch.object(sys, "path", [str(bridge_path.parent), *sys.path])
        fake_import.start()
        self.addCleanup(fake_import.stop)
        self.package = importlib.import_module("custom_components.script_agent_bridge")
        self.bridge = importlib.import_module(".conversation", self.package.__name__)
        fixture = self

        class Client:
            def __init__(self, *args, **kwargs):
                pass

            async def __aenter__(self):
                return self

            async def __aexit__(self, *args):
                pass

            async def write_event(self, event):
                transcript = Transcript.from_event(event)
                fixture.transcripts.append(transcript)
                await fixture.on_transcript(transcript)

            async def read_event(self):
                if hasattr(fixture, "reply_event"):
                    return fixture.reply_event
                return Handled(text="Va bene", context=fixture.reply_context,
                               continue_conversation=True).event()

        client = patch.object(self.bridge, "AsyncTcpClient", Client)
        client.start()
        self.addCleanup(client.stop)
        await self.package.async_setup_entry(self.hass, self.entry)
        self.entity = self.bridge.BridgeConversation(self.entry)
        self.entity.hass = self.hass

    @contextmanager
    def chat_session(self):
        yield self.session

    @contextmanager
    def chat_log(self):
        yield SimpleNamespace(async_add_assistant_content_without_tools=lambda _: None)

    @staticmethod
    def user(**properties):
        return SimpleNamespace(
            **{
                "id": "ha-user",
                "is_active": True,
                "system_generated": False,
                "is_owner": False,
                "is_admin": True,
                **properties,
            }
        )

    async def process(self, **properties):
        return await self.entity.async_process(SimpleNamespace(**{
            "text": "Sì, per favore.",
            "language": "it",
            "agent_id": "test-agent",
            "conversation_id": "requested-chat",
            "device_id": None,
            "satellite_id": None,
            "context": SimpleNamespace(user_id="ha-user"),
            **properties,
        }))

    async def claim(self, transcript, **fields):
        context = transcript.context
        msg = {
            "id": 8,
            "type": COMMAND,
            "grant": context["alias_grant"],
            "conversation_id": context["conversation_id"],
            "turn_id": context["turn_id"],
            "device_id": context.get("device_id", ""),
            "satellite_id": context.get("satellite_id", ""),
            "text": transcript.text,
            "account": "admin",
            "confirm_turn": "",
            **fields,
        }
        connection = SimpleNamespace(send_result=Mock())
        await self.commands[0][1](self.hass, connection, msg)
        connection.send_result.assert_called_once()
        message_id, result = connection.send_result.call_args.args
        self.assertEqual(message_id, 8)
        self.assertIs(type(result), bool)
        return result

    async def test_registers_once_with_string_fields_and_async_handler(self):
        await self.package.async_setup_entry(self.hass, self.entry)
        self.assertEqual(len(self.commands), 1)
        hass, handler = self.commands[0]
        self.assertIs(hass, self.hass)
        self.assertTrue(handler.asynchronous)
        self.assertEqual(handler.fields, {
            "type": COMMAND,
            **dict.fromkeys(
                ("grant", "conversation_id", "turn_id", "device_id", "satellite_id",
                 "text", "account", "confirm_turn"),
                str,
            ),
        })

    async def test_issues_private_single_use_grant_for_matching_session(self):
        async def claim_while_active(transcript):
            context = transcript.context
            self.assertEqual(set(context), {"conversation_id", "turn_id", "alias_grant"})
            self.assertEqual(context["conversation_id"], "actual-chat")
            self.assertTrue(context["turn_id"])
            self.assertGreaterEqual(len(context["alias_grant"]), 43)
            self.assertTrue(await self.claim(transcript))
            self.assertFalse(await self.claim(transcript))

        self.on_transcript.side_effect = claim_while_active
        result = await self.process()
        self.assertTrue(result.continue_conversation)
        self.assertEqual(result.conversation_id, "actual-chat")
        self.lookup.assert_awaited_once_with("ha-user")

    async def test_confirmation_requires_previously_received_prompt_and_is_consumed(self):
        async def propose(transcript):
            self.assertTrue(await self.claim(transcript))

        async def confirm(transcript):
            self.assertEqual(await self.claim(transcript, confirm_turn=proposed_turn), expected)

        for delivered in (False, True):
            self.on_transcript.side_effect = propose
            self.reply_context = {"alias_question": delivered}
            await self.process(text="Quando dico luce a destra intendo scrivania")
            proposed_turn = self.transcripts[-1].context["turn_id"]
            self.reply_context = {}
            self.on_transcript.side_effect = confirm
            expected = delivered
            await self.process(text="Sì")
            expected = False
            await self.process(text="Sì")

    async def test_non_owner_admin_can_propose_and_confirm_through_bridge(self):
        self.setup_voice()
        handler = object.__new__(ScriptAgentEventHandler)
        handler.state = self.state

        async def route(transcript):
            handler.write_event = AsyncMock()
            await handler._handle_event(transcript.event())
            self.reply_event = handler.write_event.await_args.args[0]

        async def websocket(command):
            connection = SimpleNamespace(send_result=Mock())
            await self.commands[0][1](self.hass, connection, {"id": 1, **command})
            return connection.send_result.call_args.args[1]

        self.on_transcript.side_effect = route
        self.state.hass._registry_command.side_effect = websocket
        response = await self.process(text=DEFINITION, device_id="phone")
        self.assertTrue(response.continue_conversation)
        self.assertIn("luce a destra", response.response.speech["plain"]["speech"])
        self.assertEqual(self.original, self.path.read_bytes())
        response = await self.process(text="Sì.", device_id="phone")
        self.assertFalse(response.continue_conversation)
        self.assertIn("salvat", response.response.speech["plain"]["speech"])
        self.assertIn("luce a destra", self.state.tools["lights"].name_map["target"])
        self.state.hass.call_service.assert_not_called()
        self.assertEqual(self.lookup.await_count, 2)

    async def test_destination_correction_and_confirmation_each_require_a_bridge_grant(self):
        self.setup_voice()
        handler = object.__new__(ScriptAgentEventHandler)
        handler.state = self.state
        claims = []

        async def route(transcript):
            handler.write_event = AsyncMock()
            await handler._handle_event(transcript.event())
            self.reply_event = handler.write_event.await_args.args[0]

        async def websocket(command):
            claims.append((command["turn_id"], command["confirm_turn"]))
            connection = SimpleNamespace(send_result=Mock())
            await self.commands[0][1](self.hass, connection, {"id": 1, **command})
            return connection.send_result.call_args.args[1]

        self.on_transcript.side_effect = route
        self.state.hass._registry_command.side_effect = websocket
        for text, expected in ((UNKNOWN_DESTINATION, "nome esatto"),
                               ("Scrivania", "Vuoi aggiungere")):
            response = await self.process(text=text, device_id="phone")
            self.assertTrue(response.continue_conversation)
            self.assertIn(expected, response.response.speech["plain"]["speech"])
            self.assertEqual(self.original, self.path.read_bytes())
        response = await self.process(text="Sì.", device_id="phone")
        self.assertFalse(response.continue_conversation)
        self.assertIn("salvat", response.response.speech["plain"]["speech"])
        self.assertIn("lampada laterale", self.state.tools["lights"].name_map["target"])
        self.assertEqual([link for _, link in claims], ["", claims[0][0], claims[1][0]])
        self.assertEqual(self.lookup.await_count, 3)
        self.state.hass.call_service.assert_not_called()

    async def test_admin_lost_before_yes_cannot_confirm(self):
        async def propose(transcript):
            self.assertTrue(await self.claim(transcript))

        self.reply_context = {"alias_question": True}
        self.on_transcript.side_effect = propose
        await self.process(text=DEFINITION)
        question = self.transcripts[-1].context["turn_id"]
        self.lookup.return_value = self.user(is_admin=False)

        async def confirm(transcript):
            self.assertFalse(await self.claim(transcript, confirm_turn=question))

        self.on_transcript.side_effect = confirm
        self.reply_context = {}
        await self.process(text="Sì")
        self.assertEqual(self.lookup.await_count, 2)

    async def test_device_turn_session_and_exact_text_mismatch_consume_grant(self):
        self.bridge.claim = lambda _: SimpleNamespace(turn_id="audio-turn", token="audio")
        for field in ("conversation_id", "turn_id", "device_id", "satellite_id", "text"):
            with self.subTest(field=field):
                async def try_wrong_field(transcript):
                    self.assertEqual(transcript.context["turn_id"], "audio-turn")
                    self.assertEqual(transcript.context["device_id"], "device")
                    self.assertEqual(transcript.context["satellite_id"], "satellite")
                    self.assertFalse(await self.claim(transcript, **{field: "different"}))
                    self.assertFalse(await self.claim(transcript))

                self.on_transcript.side_effect = try_wrong_field
                await self.process(device_id="device", satellite_id="satellite")
        self.lookup.assert_not_awaited()

    async def test_anonymous_or_mismatched_session_never_gets_grant(self):
        for user_id in (None, "", 7, "other-account"):
            with self.subTest(user_id=user_id):
                await self.process(context=SimpleNamespace(user_id=user_id))
                self.assertEqual(self.transcripts[-1].context, {
                    "conversation_id": "actual-chat",
                })
        await self.process(context=SimpleNamespace())
        self.assertNotIn("alias_grant", self.transcripts[-1].context)

    async def test_requires_active_non_system_admin_and_admin_selector(self):
        cases = (
            ({"is_owner": False}, "admin", True),
            ({"is_owner": True}, "admin", True),
            ({"is_admin": False}, "admin", False),
            ({"is_admin": "true"}, "admin", False),
            ({"is_active": False}, "admin", False),
            ({"system_generated": True}, "admin", False),
            ({}, "owner", False),
            ({}, "HA-USER", False),
            ({}, "ha-user", False),
        )
        for properties, account, expected in cases:
            with self.subTest(properties=properties, account=account):
                self.lookup.return_value = self.user(**properties)

                async def try_account(transcript):
                    self.assertIs(await self.claim(transcript, account=account), expected)

                self.on_transcript.side_effect = try_account
                await self.process()

    async def test_revokes_unclaimed_grant_after_processing_or_transport_failure(self):
        await self.process()
        self.assertFalse(await self.claim(self.transcripts[-1]))
        self.on_transcript.side_effect = OSError
        result = await self.process()
        self.assertEqual(result.response.error[0], "unknown")
        self.assertFalse(await self.claim(self.transcripts[-1]))
        self.lookup.assert_not_awaited()

    async def test_removes_expired_grant_while_turn_is_in_progress(self):
        alias_grant = importlib.import_module(".alias_grant", self.package.__name__)

        async def claim_after_expiry(transcript):
            pending = self.hass.data[alias_grant._DATA_ALIAS_GRANTS]
            self.assertIn(transcript.context["alias_grant"], pending)
            await asyncio.sleep(0.02)
            self.assertNotIn(transcript.context["alias_grant"], pending)
            self.assertFalse(await self.claim(transcript))

        self.on_transcript.side_effect = claim_after_expiry
        with patch.object(alias_grant, "_GRANT_MAX_AGE", 0.01):
            await self.process()
        self.lookup.assert_not_awaited()

    async def test_claim_cannot_be_replayed_or_authorized_after_turn_closes(self):
        lookup_started = asyncio.Event()
        end_lookup = asyncio.Event()
        pending = None

        async def slow_lookup(user_id):
            lookup_started.set()
            await end_lookup.wait()
            return self.user()

        async def begin_claim(transcript):
            nonlocal pending
            pending = asyncio.create_task(self.claim(transcript))
            await asyncio.wait_for(lookup_started.wait(), 1)
            self.assertFalse(await self.claim(transcript))

        self.lookup.side_effect = slow_lookup
        self.on_transcript.side_effect = begin_claim
        try:
            await self.process()
        finally:
            end_lookup.set()
            if pending is not None:
                self.assertFalse(await pending)
        self.lookup.assert_awaited_once_with("ha-user")

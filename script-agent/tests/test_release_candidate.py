"""Regression tests for the deployment candidate. Only local fixtures and mocks."""
import asyncio
import json
import tempfile
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from unittest.mock import AsyncMock, Mock, patch

from conversation import ConversationCoordinator
from diagnostics import Diagnostics, measure
from italian_stt import agree
from providers import ChatRouter, OpenAIProvider, ProviderConfig, ProviderError, ToolAdapter
from stt import AudioFormat, SttConfig, SttProfile, SttRuntime
from test_conversation import fixture
from test_named_light_area import AREA, LABEL, outdoor


def config():
    chat = dict(kind="api", endpoint="https://example.com/v1", model="chat")
    return ProviderConfig.parse(dict(mode="hybrid", chat=chat, chat_fallback=chat))


class CandidateTests(unittest.TestCase):
    def test_bad_reply_uses_exactly_one_fallback(self):
        for bad in (None, {}, {"choices": [None]}, {"choices": [{}]},
                    {"choices": [{"message": {"content": "   "}}]},
                    {"choices": [{"message": {"content": ""}}]}):
            transport = Mock(side_effect=[bad, {"choices": [{"message": {"content": "ok"}}]}])
            router = ChatRouter(config(), factory=lambda p: OpenAIProvider(p, transport=transport))
            with self.subTest(reply=bad):
                self.assertEqual(router.chat("Domanda", []), "ok")
                self.assertEqual(transport.call_count, 2)
                for call in transport.call_args_list:
                    self.assertNotIn("tools", call.args[1])

    def test_oversized_profile_cannot_replace_working_config(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "providers.json"
            original = config()
            original.save(path)
            oversized = replace(original, chat=replace(original.chat, api_key="à" * 17000))
            with self.assertRaises(ValueError):
                oversized.save(path)
            self.assertEqual(ProviderConfig.load(path), original)

    def test_italian_prefix_and_pause_without_changing_the_words(self):
        self.assertEqual(agree(["Ciao, l’assistente. Spegni la luce in studio.",
                                "Ti parlo in italiano. Spegni la luce in studio."]),
                         "Spegni la luce in studio.")
        self.assertEqual(agree(["Ciao assistente, Accendi la luce in studio Obby.",
                                "Ti parlo in italiano, Accendi la luce in studio, Obby."]),
                         "Accendi la luce in studio Obby.")
        for a,b in (("21,5 gradi", "21 5 gradi"), ("Spegni?", "Spegni"),
                    ("spegni", "non spegnere"), ("spegni in Studio", "spegni in Studio Hobby"),
                    ("Sì, spegni", "Sì spegni"), ("22<unk>", "22<unk>")):
            self.assertIsNone(agree(["Ciao, l'assistente. " + a, "Ti parlo in italiano. " + b]))


class LiveTests(unittest.IsolatedAsyncioTestCase):
    async def test_local_and_hybrid_outage_with_wan_denied(self):
        for enabled in (False, True):
            state, _ = outdoor()
            state.provider_config = config() if enabled else ProviderConfig()
            if enabled:
                state.chat_router = ChatRouter(state.provider_config)
            agent = ConversationCoordinator(state)
            with patch("socket.getaddrinfo", side_effect=OSError("DNS offline")) as dns, \
                    patch("socket.socket.connect", side_effect=OSError("WAN offline")) as network:
                if enabled:
                    failed = await agent.handle("phone", "Perché il cielo è blu?", "it")
                    self.assertIn("chat-unavailable", failed.issues)
                    self.assertFalse(failed.calls)
                plan = await agent.handle("phone", "Accendi luce fuori", "it", dry_run=True)
                self.assertEqual(plan.targets, (AREA,))
                self.assertEqual(dns.call_count, 2 if enabled else 0)
                network.assert_not_called()
                state.hass.call_service.assert_not_called()

    async def test_api_only_validated_action_and_separate_chat_with_fixture_transport(self):
        state, tool = outdoor()
        profile = config().chat
        cfg = replace(config(), mode="api", tools=profile, chat_fallback=None)
        state.provider_config = cfg
        fn = {"name":tool.name, "arguments":json.dumps({"stanza": LABEL, "luminosita":100})}
        transport = Mock(side_effect=[
            {"choices":[{"message":{"tool_calls":[{"function":fn}]}}]},
            {"choices":[{"message":{"content":"Risposta."}}]},
        ])
        state.recognizer = ToolAdapter(OpenAIProvider(profile, transport=transport))
        state.recognizer.load([tool.tool])
        state.chat_router = ChatRouter(cfg, factory=lambda p: OpenAIProvider(p, transport=transport))
        agent = ConversationCoordinator(state)
        plan = await agent.handle("one", "Accendi luce fuori", "it", dry_run=True)
        self.assertEqual(plan.targets, (AREA,), plan.issues)
        reply = await agent.handle("two", "Perché il cielo è blu?", "it", dry_run=True)
        self.assertEqual(reply.text, "Risposta.")
        self.assertEqual(transport.call_count, 2)
        self.assertNotIn("tools", transport.call_args_list[1].args[1])
        state.hass.call_service.assert_not_called()

    async def test_acceptance_is_brief_and_does_not_claim_a_physical_change(self):
        state = fixture()
        self.addCleanup(state.llama_executor.shutdown)
        reply = await ConversationCoordinator(state).handle("phone", "accendi studio", "it")
        self.assertEqual(reply.kind, "accepted")
        self.assertEqual(reply.text, "Comando accettato.")
        state.hass.call_service.assert_awaited_once()

    async def test_unavailable_chat_does_not_consume_default_executor(self):
        state = fixture()
        self.addCleanup(state.llama_executor.shutdown)
        state.diagnostics = Diagnostics()
        entered, release = threading.Event(), threading.Event()

        def hang(*args):
            with measure("chat-primary", "api"):
                entered.set()
                release.wait(3)
                raise ProviderError("unavailable")

        state.chat_router = Mock(share_home=False)
        state.chat_router.chat.side_effect = hang
        loop = asyncio.get_running_loop()
        loop.set_default_executor(ThreadPoolExecutor(max_workers=1))
        agent = ConversationCoordinator(state)
        task = asyncio.create_task(agent.handle("chat", "Perché il cielo è blu?", "it"))
        try:
            async with asyncio.timeout(1):
                while not entered.is_set():
                    await asyncio.sleep(.005)
                self.assertEqual(await asyncio.to_thread(lambda: "local"), "local")
                self.assertEqual((await agent.handle("home", "accendi studio", "it",
                                                     dry_run=True)).kind, "action")
        finally:
            release.set()
            result = await task
        self.assertIn("chat-unavailable", result.issues)
        self.assertEqual(state.diagnostics.snapshot()[0]["stages"][0]["stage"], "chat-primary")
        state.hass.call_service.assert_not_called()

    async def test_speech_stage_reports_both_timings_without_content(self):
        diag = Diagnostics()
        p = SttProfile(kind="wyoming")
        stt = SttRuntime(SttConfig(p), provider=AsyncMock(return_value="private"),
                         diagnostics=diag, accelerator=Mock(try_decode=AsyncMock(return_value=None)))
        await stt.primary("one", "token", b"xx"*16000, AudioFormat(16000,2,1), "it", "session")
        event = diag.snapshot()[0]
        self.assertNotIn("private", json.dumps(event))
        step = event["stages"][0]
        self.assertEqual(step["provider"], "wyoming")
        self.assertIn("first_pass_ms", step)
        self.assertIn("primary_ms", step)
        self.assertEqual(step["audio_ms"], 1000)

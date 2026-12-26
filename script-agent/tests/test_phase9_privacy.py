"""Verify isolation of assistant memory and audio sent for speech recovery."""

import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock

from conversation import ConversationCoordinator
from hass_api import SatelliteInfo, ServiceDispatchError
from italian_stt import Disagreement
from providers import OpenAIProvider, Profile
from stt import AudioFormat, SttConfig, SttProfile, SttRuntime
from test_conversation import fixture
from test_fast_areas import area_setup
from test_light_levels import fixture as light_fixture
from test_phase7_planning import InlineExecutor


class PairedAudioTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        state = fixture()
        self.addCleanup(state.llama_executor.shutdown)
        state.llama_executor = InlineExecutor()
        state.recognizer.get_tool_calls = lambda text, _: (
            [("light", {"target": "Studio"} if text == "accendi studio" else {})], "")
        self.provider = AsyncMock(side_effect=["accendi", "studio"])
        self.runtime = SttRuntime(
            SttConfig(SttProfile(kind="wyoming"), SttProfile(kind="api", protocol="deepseek")),
            provider=self.provider)
        state.stt_runtime = self.runtime
        self.agent = ConversationCoordinator(state)

    async def speak(self, turn, text, origin=("device-a", ""), chat="shared"):
        self.runtime.vault.put(turn, turn, b"\x00\x01" * len(turn), AudioFormat(), chat)
        if isinstance(text, Disagreement):
            self.runtime.vault.records[turn].disagreement = text
            text = "[Audio poco chiaro]"
        return await self.agent.handle(chat, text, "it", turn_id=turn,
                                       origin=origin, audio_token=turn)

    async def test_unrelated_or_acknowledgment_audio_is_never_sent(self):
        for index, text in enumerate(("sì", "confermo", "sì sì", "va bene", "ok",
                                      "dove si trova Parigi", "ho un appuntamento alle cinque",
                                      "la valvxyz", "qual è la luce dello studio",
                                      "quando accendi lo studio?", "accendi la tua immaginazione",
                                      Disagreement(("lo studio", "va bene")),
                                      Disagreement(("accendi studio", "ho un appuntamento")))):
            with self.subTest(text=text):
                chat = f"chat-{index}"
                first = f"first-{index}"
                self.assertEqual((await self.speak(first, "accendi", chat=chat)).kind, "clarify")
                result = await self.speak(f"second-{index}", text, chat=chat)
                self.assertNotEqual(result.kind, "accepted")
                self.assertIsNone(self.runtime.vault.get(chat, first))
        self.provider.assert_not_awaited()
        self.agent.state.hass.call_service.assert_not_awaited()

    async def test_other_origin_cannot_release_audio_from_its_namesake_chat(self):
        self.assertEqual((await self.speak("first", "accendi")).kind, "clarify")
        foreign = await self.speak("foreign", "lo studio", origin=("device-b", ""))
        self.assertNotEqual(foreign.kind, "accepted")
        self.provider.assert_not_awaited()
        result = await self.speak("second", "lo studio")
        self.assertEqual(result.kind, "accepted", result.issues)
        self.assertEqual([x.args[1] for x in self.provider.await_args_list],
                         [b"\x00\x01" * len(turn) for turn in ("first", "second")])
        self.assertEqual(self.runtime.vault.size, 0)

    async def test_local_reminder_does_not_store_an_acknowledgment_as_the_command(self):
        state, _ = area_setup()
        state.provider_config = SimpleNamespace(tools=SimpleNamespace(kind="gemma"))
        state.llama_executor = InlineExecutor()
        state.recognizer = SimpleNamespace(get_tool_calls=lambda *_: ([], ""))
        state.stt_runtime = self.runtime
        self.agent = ConversationCoordinator(state)
        first = await self.speak("request", "Accendi alluce di studio")
        self.assertEqual(first.kind, "clarify")
        self.assertIsNotNone(self.runtime.vault.get("shared", "request"))
        reminder = await self.speak("ack", "Sì")
        self.assertEqual(reminder.kind, "clarify")
        self.assertEqual(reminder.pending_text, first.pending_text)
        self.assertEqual(self.runtime.vault.size, 0)
        self.provider.assert_not_awaited()


class OriginTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.state = light_fixture()
        self.agent = ConversationCoordinator(self.state)

    async def say(self, text, origin=("device", "satellite-a"), **options):
        return await self.agent.handle("shared", text, "it", origin=origin, **options)

    async def test_unresolved_satellites_separate_references_and_summaries(self):
        first = await self.say("Luce studio magenta", dry_run=True)
        self.assertEqual(first.kind, "action")
        self.assertFalse((await self.say("spegnila", ("device", "satellite-b"), dry_run=True)).calls)
        self.assertFalse((await self.say("e al 20%", ("other-device", "satellite-a"), dry_run=True)).calls)
        self.assertFalse((await self.say("e al 20%", (), dry_run=True)).calls)
        self.assertIn("20%", (await self.say("e al 20%", dry_run=True))._command)
        own = await self.say("Qual è il mio ultimo comando?", dry_run=True)
        foreign = await self.say("Qual è il mio ultimo comando?", ("device", "satellite-b"), dry_run=True)
        self.assertIn("20%", own.text)
        self.assertIn("Non trovo comandi", foreign.text)

    async def test_resolved_satellites_separate_the_tester_context_without_raw_ids(self):
        studio = SatelliteInfo(entity_id="assist_satellite.studio")
        kitchen = SatelliteInfo(entity_id="assist_satellite.kitchen")
        await self.say("Luce studio magenta", (), satellite=studio, dry_run=True)
        self.assertFalse((await self.agent.plan("shared", "spegnila", "it", satellite=kitchen)).calls)
        self.assertEqual((await self.agent.plan("shared", "e al 20%", "it", satellite=studio)).kind,
                         "action")

    async def test_chat_memory_and_idempotency_have_the_same_origin_scope(self):
        messages = []
        self.state.chat_router = SimpleNamespace(
            share_home=True, chat=lambda text, history: messages.append((text, history)) or "Risposta")
        await self.say("Come si forma la neve?")
        await self.say("Luce studio magenta")
        await self.say("Cosa ti ho chiesto finora?", ("other", "satellite-a"))
        self.assertEqual(messages[-1][1], [])
        await self.say("Cosa ti ho chiesto finora?")
        self.assertEqual([entry["kind"] for entry in messages[-1][1]], ["chat", "home"])

        one = await self.say("Luce studio magenta", turn_id="shared-id")
        two = await self.say("Accendi la piantana", ("other", "satellite-a"), turn_id="shared-id")
        self.assertNotEqual(one.targets, two.targets)
        self.assertIs(await self.say("Luce studio magenta", turn_id="shared-id"), one)
        self.assertEqual(self.state.hass.call_service.await_count, 3)

    async def test_partial_dispatch_breaks_pronoun_resolution(self):
        self.assertEqual((await self.say("Luce studio magenta")).kind, "accepted")
        self.state.hass.check_services = AsyncMock()
        self.state.hass.call_service.side_effect = [None, ServiceDispatchError("service-rejected")]
        failed = await self.say("Accendi salone e cucina")
        self.assertEqual(failed.kind, "error")
        self.assertEqual([item["status"] for item in failed.results], ["accepted", "failed"])
        self.assertFalse((await self.say("spegnila")).calls)
        self.assertEqual(self.state.hass.call_service.await_count, 3)


class ProviderPrivacyTests(unittest.TestCase):
    def test_chat_filters_every_message_with_extended_history_off(self):
        sent = []

        def transport(_, payload):
            sent.extend(entry["content"] for entry in payload["messages"])
            return {"choices": [{"message": {"content": "ok"}}]}

        provider = OpenAIProvider(Profile(kind="api", model="chat"), transport=transport)
        provider.chat("Domanda light.studio",
                      [{"user": "Prima sensor.anidride", "assistant": "Risposta codice_stanza"}],
                      instructions="Guida script.interno")
        self.assertNotIn("Per i comandi precedenti", sent[0])
        for message, word in zip(sent, ("Guida", "Prima", "Risposta", "Domanda"), strict=True):
            self.assertIn(f"{word} [omesso]", message)

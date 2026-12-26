"""An observed recognition error is a reason to ask, never to dispatch."""
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock

from conversation import ConversationCoordinator
from hass_api import SatelliteInfo
from test_action_validation import state
from test_phase7_planning import InlineExecutor


class DictionaryTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.state = state()
        self.names = self.state.tools["devices"].name_map["target"]
        self.names["scrivania"] = ["light.studio"]
        self.state.llama_executor = InlineExecutor()
        self.state.hass = SimpleNamespace(call_service=AsyncMock())
        self.state.provider_config = SimpleNamespace(tools=SimpleNamespace(kind="gemma"))
        self.seen = []
        def propose(text, language, history):
            self.seen.append((text, history))
            return [], ""
        self.state.recognizer = SimpleNamespace(get_tool_calls_with_history=propose)
        self.coord = ConversationCoordinator(self.state)

    async def turn(self, text, session="a", **kwargs):
        return await self.coord.handle(session, text, "it", **kwargs)

    async def test_pronoun_recap_keeps_spoken_alias_instead_of_shortest_catalog_name(self):
        self.names["esempio_studio"] = ["light.studio"]
        await self.turn("Accendi scrivania", dry_run=True)
        await self.turn("Spegnila", dry_run=True)
        recap = await self.turn("Qual è il mio ultimo comando?", dry_run=True)
        self.assertIn("Spegni scrivania", recap.text)
        self.assertNotIn("esempio_studio", recap.text)
        self.assertFalse(recap.calls)

    async def test_split_synthetic_reading_can_only_suggest_an_existing_alias(self):
        phrase = "Asciò in iscrivania!"
        question = await self.turn(phrase, dry_run=True)
        self.assertEqual(question.kind, "clarify")
        self.assertIn("accendere", question.text)
        self.assertIn("scrivania", question.text)
        self.assertFalse(question.calls)
        result = await self.turn("Sì.", dry_run=True)
        self.assertEqual(result.targets, ("light.studio",))
        self.assertEqual(result.calls[0].variables["action"], "on")
        self.assertFalse(self.seen)
        self.names["iscrivania"] = ["light.hobby"]
        blocked = await self.turn(phrase, session="other", dry_run=True)
        self.assertNotEqual(blocked.source, "dictionary")
        self.assertFalse(blocked.calls)
        self.state.hass.call_service.assert_not_awaited()

    async def test_unclear_pronoun_without_history_asks_for_a_full_command_locally(self):
        question = await self.turn("Spenila.", dry_run=True)
        self.assertEqual(question.kind, "clarify")
        self.assertFalse(question.calls)
        self.assertFalse(self.seen)
        self.assertFalse((await self.turn("Sì.", dry_run=True)).calls)

    async def test_pronoun_needs_a_prior_single_light_then_explicit_confirmation(self):
        for phrase in ("Spenila.", "Spelli là!", "Spegila"):
            first = await self.turn("Accendi scrivania", phrase, dry_run=True)
            self.assertEqual(first.targets, ("light.studio",))
            ask = await self.turn(phrase, phrase, dry_run=True)
            self.assertEqual(ask.kind, "clarify")
            self.assertFalse(ask.calls)
            self.assertIn("spegnere", ask.text.casefold())
            self.assertIn("scrivania", ask.text.casefold())
            result = await self.turn("Sì.", phrase, dry_run=True)
            self.assertEqual(result.kind, "action")
            self.assertEqual(result.calls[0].variables, {"target": "light.studio", "action": "off"})
            self.assertFalse((await self.turn("Sì.", phrase, dry_run=True)).calls)
        self.assertEqual(self.seen, [])
        self.state.hass.call_service.assert_not_awaited()

    async def test_attached_verb_and_real_alias_need_confirmation_once(self):
        self.names["comodino"] = ["light.hobby"]
        for phrase, target, verb in (("Speniscrivania", "light.studio", "off"),
                                     ("Spini comodino.", "light.hobby", "off"),
                                     ("Asciani scrivania", "light.studio", "on")):
            plan = await self.turn(phrase, phrase)
            self.assertEqual(plan.kind, "clarify")
            self.assertFalse(plan.calls)
            result = await self.turn("Sì", phrase, turn_id="confirmed")
            self.assertEqual(result.kind, "accepted")
            self.assertEqual(result.calls[0].variables, {"target": target, "action": verb})
            await self.turn("Sì", phrase, turn_id="confirmed")
        self.assertEqual(self.state.hass.call_service.await_count, 3)
        self.assertFalse(self.seen)

    async def test_standalone_false_transcription_of_cancel_consumes_the_question(self):
        for phrase in ("Anolla", "Annolla.", "Annulla!"):
            await self.turn("Speniscrivania", phrase)
            self.assertEqual((await self.turn(phrase, phrase)).kind, "cancelled")
            self.assertFalse((await self.turn("sì", phrase)).calls)
        self.state.hass.call_service.assert_not_awaited()

    async def test_only_exact_alias_and_no_negations_compounds_or_group(self):
        for text in ("Non speni scrivania", "Spini scrivania e cucina", "Speniscrivania?",
                     "Spenilampada", "Spini corridoio LED", "Spini scrivanie", "Spini Studio Obby"):
            result = await self.turn(text, text)
            self.assertNotEqual(result.source, "dictionary")
            self.assertFalse((await self.turn("sì", text)).targets)
        self.state.hass.call_service.assert_not_awaited()

    async def test_change_session_scope_cancel_or_new_command_cannot_replay_a_suggestion(self):
        await self.turn("Speniscrivania", dry_run=True)
        self.assertFalse((await self.turn("Sì")).calls)
        await self.turn("Speniscrivania", "sat", satellite=SatelliteInfo(area_id="office"))
        self.assertFalse((await self.turn("Sì", "sat")).calls)
        await self.turn("Speniscrivania", "c")
        self.assertFalse((await self.turn("Sì", "d")).calls)
        await self.turn("Speniscrivania", "z")
        await self.turn("Accendi scrivania", "z", dry_run=True)
        self.assertFalse((await self.turn("Sì", "z")).calls)
        self.names["scrivania"] = ["light.hobby"]
        self.state.configuration_revision += 1
        self.assertFalse((await self.turn("Sì", "c")).calls)
        self.state.hass.call_service.assert_not_awaited()

    async def test_cloud_cannot_accept_a_dictionary_question_on_own(self):
        from stt import AudioFormat, SttConfig, SttProfile, SttRuntime
        runtime = SttRuntime(SttConfig(SttProfile(kind="wyoming"), SttProfile(kind="api")))
        runtime.correct = AsyncMock(return_value=(["Spegni scrivania", "scrivania"], [10, 11]))
        self.state.stt_runtime = runtime
        for turn, text in (("t1", "Speniscrivania"), ("t2", "boh")):
            runtime.vault.put(turn, turn, b"abcd", AudioFormat(), "a")
            result = await self.turn(text, turn_id=turn, audio_token=turn)
            self.assertFalse(result.calls)
        runtime.correct.assert_not_awaited()
        self.state.hass.call_service.assert_not_awaited()

    async def test_no_pronoun_after_a_topic_change(self):
        await self.turn("Accendi scrivania", dry_run=True)
        await self.turn("Qualcosa di diverso", dry_run=True)
        for chat in ("a", "new"):
            self.assertFalse((await self.turn("Spenila.", chat, dry_run=True)).calls)
            self.assertFalse((await self.turn("Sì", chat, dry_run=True)).calls)

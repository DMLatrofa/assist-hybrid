"""Exercise clarification before asking a second engine to transcribe audio."""
import unittest
from datetime import datetime
from unittest.mock import AsyncMock, Mock

from conversation import ConversationCoordinator
from italian_stt import decode_views, Disagreement
from stt import AudioFormat, SttConfig, SttProfile, SttRuntime, SttUnavailable
from test_conversation import fixture
from test_phase7_planning import InlineExecutor


def disagree(first="accendi studo", second="accendi stud", language="it"):
    greetings = ("Hello, assistant. ", "I speak English. ") if language == "en" else (
        "Ciao, assistente. ", "Ti parlo in italiano. ")
    return decode_views([greetings[0] + first, greetings[1] + second], language=language)


class AskFirstTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.state = fixture()
        self.addCleanup(self.state.llama_executor.shutdown)
        self.state.llama_executor = InlineExecutor()
        self.provider = AsyncMock(side_effect=["accendi", "studio"])
        self.engine = Mock(try_decode=AsyncMock())
        self.engine.languages = ("it", "en")
        self.runtime = SttRuntime(
            SttConfig(SttProfile(kind="wyoming"), SttProfile(kind="api", protocol="deepseek")),
            provider=self.provider, accelerator=self.engine)
        self.state.stt_runtime = self.runtime
        self.agent = ConversationCoordinator(self.state)
        self.first = b"AB" * 8000
        self.second = b"CD" * 8000

    async def say(self, value, turn="a", session="one", preview=False, language="it"):
        self.engine.try_decode.return_value = value
        voice = self.first if turn == "a" else self.second
        text = await self.runtime.primary(turn, turn, voice, AudioFormat(), language, session,
                                          revision=self.state.configuration_revision)
        if isinstance(value, Disagreement):
            self.assertEqual(text, "[Audio poco chiaro]")
        return await self.agent.handle(session, text, language, turn_id=turn,
                                       audio_token=turn, dry_run=preview)

    def _studio_agent(self):
        from test_studio_white import fixture as white_fixture
        self.state = white_fixture()
        self.state.stt_runtime = self.runtime
        self.agent = ConversationCoordinator(self.state)

    async def test_equivalent_room_shortcuts_dispatch_one_light_in_preview(self):
        from test_named_devices import KITCHEN, SALONE, CORRIDOR, LIGHTS, MEMBERS
        self._studio_agent()
        tool = self.state.tools[LIGHTS]
        tool.name_map["target"]["LED corridoio"] = [CORRIDOR]
        tool.field_targets["target"].append(CORRIDOR)
        tool.tool["function"]["parameters"]["properties"]["target"]["enum"].append("LED corridoio")
        for member in MEMBERS:
            self.state.hass_info.entities.pop(member)
        self.state.set_home_info(self.state.hass_info)
        for i, (pair, target) in enumerate((
            (("Speni in studio?", "Spegni studio."), "light.esempio_studio"),
            (("Spegni lo studio?", "Spegni lo studio."), "light.esempio_studio"),
            (("speni cucina", "spegni la cucina"), KITCHEN),
            (("spegni il salone", "spegni salone"), SALONE),
            (("speni in corridoio", "spegni il corridoio"), CORRIDOR),
        )):
            with self.subTest(pair=pair):
                result = await self.say(disagree(*pair), f"audio{i}", f"room{i}", preview=True)
                self.assertEqual(result.kind, "action", result.issues)
                self.assertEqual(result.targets, (target,))
                self.assertEqual([c.variables for c in result.calls], [{"target": target, "action": "off"}])
                self.assertEqual(self.runtime.vault.size, 0)
        self.provider.assert_not_awaited()
        self.state.hass.call_service.assert_not_called()

    async def test_equivalent_heating_readings_have_one_room_and_action(self):
        from test_room_heating import heating, CONTROL
        self.state = heating()
        self.state.stt_runtime = self.runtime
        self.agent = ConversationCoordinator(self.state)
        for i, (pair, kind, expected) in enumerate((
            (("speni il termosifone dello studio", "spegni riscaldamento in studio"), "action", "off"),
            (("accendi termosifone in studio", "accendi il riscaldamento nello studio"), "action", "on"),
            (("spegni termosifone in studio", "spegni termosifone in studio Hobby"), "clarify", None),
            (("accendi termosifone in studio", "spegni termosifone in studio"), "clarify", None),
        )):
            with self.subTest(pair=pair):
                result = await self.say(disagree(*pair), f"heat{i}", f"room{i}", preview=True)
                self.assertEqual(result.kind, kind, result.issues)
                self.assertEqual([(c.tool_id, c.variables) for c in result.calls],
                                 [(CONTROL, {"stanza": "studio", "action": expected})] if expected else [])
        self.provider.assert_not_awaited()
        self.state.hass.call_service.assert_not_awaited()

    async def test_different_rooms_actions_and_questions_still_need_clarification(self):
        self._studio_agent()
        for i, pair in enumerate((
            ("speni studio", "spegni studio Hobby"),
            ("speni cucina", "spegni veranda"),
            ("spegni studio", "accendi studio"),
            ("spegni studio", "non spegnere studio"),
            ("spegni studio", "spegni il termosifone in studio"),
            ("spegni studio", "spegni studio e cucina"),
            ("spegni studio?", "speni lo studio?"),
            ("stai in studio", "spegni studio"),
            ("speni in studio?", "speni studio."),
        )):
            with self.subTest(pair=pair):
                result = await self.say(disagree(*pair), f"audio{i}", f"guard{i}", preview=True)
                self.assertFalse(result.calls)
                self.assertIn("stt-disagreement", result.issues)
        self.provider.assert_not_awaited()
        self.state.hass.call_service.assert_not_called()

    async def test_clear_studio_repeat_after_disagreement_is_local_and_bulb_only(self):
        from test_studio_white import fixture as white_fixture
        self.state = white_fixture()
        self.state.stt_runtime = self.runtime
        self.agent = ConversationCoordinator(self.state)
        for i, repeat in enumerate(("spegni luce studio", "spegni studio")):
            session = "studio" + str(i)
            first = await self.say(disagree("spegni luce studio", "spegni la luce dello studio"),
                                   session + "a", session, preview=True)
            self.assertIn("stt-disagreement", first.issues)
            self.assertFalse(first.calls)
            result = await self.say(repeat, session + "b", session, preview=True)
            self.assertEqual(result.kind, "action", result.issues)
            self.assertEqual([c.variables for c in result.calls], [{"target": "light.esempio_studio", "action": "off"}])
        self.provider.assert_not_awaited()
        self.state.hass.call_service.assert_not_called()

    async def test_two_readings_of_the_same_calendar_question(self):
        clock = self.state.hass.get_local_time = AsyncMock(
            return_value=datetime.fromisoformat("2026-12-26T14:05:21+01:00"))
        for i, (first, second, expected) in enumerate((
            ("che giorno è oggi?", "che giorno oggi.", "Oggi è sabato 26 dicembre 2026."),
            ("che giorno della settimana è?", "che giorno della settimana è.", "Oggi è sabato."),
            ("dimmi data e ora", "dimmi la data e l'ora", "Oggi è sabato 26 dicembre 2026. Sono le 14 e 5 minuti."),
        )):
            with self.subTest(first=first):
                clock.reset_mock()
                res = await self.say(disagree(first, second), turn=str(i))
                self.assertEqual((res.kind, res.text, res.source), ("reply", expected, "home-extra"))
                self.assertFalse(res.calls or res.targets or res.issues)
                clock.assert_awaited_once_with()
                self.assertEqual(self.runtime.vault.size, 0)
        self.provider.assert_not_awaited()
        self.state.hass.call_service.assert_not_awaited()

    async def test_calendar_requires_same_request_and_no_pending_action(self):
        clock = self.state.hass.get_local_time = AsyncMock()
        for i, pair in enumerate((
            ("che giorno è?", "che ore sono?"),
            ("che data è?", "che giorno è domani?"),
            ("che giorno è?", "accendi la luce"),
            ("dimmi data e ora", "dimmi da te ora"),
            ("accendi led cucina?", "accendi led cucina"),
        )):
            res = await self.say(disagree(*pair), turn=str(i), session=str(i))
            self.assertEqual(res.issues, ["stt-disagreement"], pair)
        self.assertEqual((await self.say("accendi")).kind, "clarify")
        res = await self.say(disagree("che giorno è oggi?", "che giorno oggi"), "b")
        self.assertEqual(res.issues, ["stt-disagreement"])
        clock.assert_not_awaited()
        self.provider.assert_not_awaited()
        self.state.hass.call_service.assert_not_awaited()

    async def test_repeat_is_local_no_candidate_is_executed(self):
        first = await self.say(disagree("accendi studio", "accendi studo"))
        self.assertEqual(first.kind, "clarify")
        self.assertEqual(first.calls, [])
        self.provider.assert_not_awaited()
        self.state.hass.call_service.assert_not_awaited()
        self.assertEqual(self.runtime.vault.size, len(self.first))
        self.assertNotIn("studo", repr(self.runtime.diagnostics))
        self.assertEqual((await self.say("accendi studio", "b")).kind, "accepted")
        self.state.hass.call_service.assert_awaited_once()
        self.provider.assert_not_awaited()
        self.assertEqual(self.runtime.vault.size, 0)

    async def test_openai_also_waits_for_failed_clarification(self):
        self.runtime.config = SttConfig(SttProfile(kind="wyoming"), SttProfile(
            kind="api", endpoint="https://api.openai.com/v1", model="gpt-transcribe", api_key="synthetic-key"))
        self.assertEqual((await self.say(disagree())).kind, "clarify")
        self.provider.assert_not_awaited()
        await self.say(disagree("accendi studio", "accendi stud"), "b")
        self.assertEqual([x.args[1] for x in self.provider.await_args_list], [self.first, self.second])
        self.assertTrue(all(x.args[0].protocol == "openai" for x in self.provider.await_args_list))

    async def test_cloud_recording_cannot_use_an_alias_reassigned_after_transcription(self):
        self._two_room_recognizer()
        self.provider.side_effect = ["accendi studio"]
        config = SttConfig(SttProfile(kind="api", protocol="deepseek"), SttProfile(kind="api"))
        runtime = self.state.stt_runtime = SttRuntime(config, provider=self.provider)
        text = await runtime.primary("a", "a", self.first, AudioFormat(), "it", "one",
                                     revision=self.state.configuration_revision)
        self.state.tools["light"].name_map["target"]["Studio"] = ["light.hobby"]
        self.state.configuration_revision += 1
        plan = await self.agent.handle("one", text, "it", turn_id="a", audio_token="a", dry_run=True)
        self.assertEqual(plan.issues, ["configuration-changed"])
        self.assertFalse(plan.calls or plan.targets)
        self.assertEqual(runtime.vault.size, 0)

    async def test_lost_cloud_turn_cannot_be_reinterpreted_as_typed_input(self):
        self._two_room_recognizer()
        config = SttConfig(SttProfile(kind="api", protocol="deepseek"), SttProfile(kind="api"))
        self.provider.side_effect = ["accendi studio"]
        runtime = self.state.stt_runtime = SttRuntime(config, provider=self.provider)
        text = await runtime.primary("lost", "token", self.first, AudioFormat(), "it", "one",
                                     revision=self.state.configuration_revision)
        runtime.vault.discard_unbound("one", "lost", "token")
        self.state.tools["light"].name_map["target"]["Studio"] = ["light.hobby"]
        self.state.configuration_revision += 1
        plan = await self.agent.handle("one", text, "it", turn_id="lost", audio_token="token", dry_run=True)
        self.assertFalse(plan.calls or plan.targets)
        self.assertEqual(plan.issues, ["missing-audio-reference"])
        self.state.recognizer.get_tool_calls.assert_not_called()

    async def test_two_uncertain_related_turns_recover_one_pair_only(self):
        first = await self.say(disagree())
        self.assertEqual(first.kind, "clarify")
        self.provider.assert_not_awaited()
        second = await self.say(disagree("accendi studio", "accendi stud"), "b")
        self.assertEqual(second.kind, "accepted", second.issues)
        self.assertEqual([x.args[1] for x in self.provider.await_args_list], [self.first, self.second])
        self.assertTrue(all(x.args[0].protocol == "deepseek" for x in self.provider.await_args_list))
        self.assertEqual(self.runtime.vault.size, 0)
        await self.agent.handle("one", "[Audio poco chiaro]", "it", turn_id="b", audio_token="b")
        self.assertEqual(self.provider.await_count, 2)
        self.state.hass.call_service.assert_awaited_once()

    def _two_room_recognizer(self):
        tool = self.state.tools["light"]
        tool.name_map["target"]["Cucina"] = ["light.cucina"]
        tool.capability_domains = {"light"}
        allowed = {"accendi studio": "Studio", "accendi cucina": "Cucina",
                   "turn on the studio light": "Studio", "turn on cucina": "Cucina"}
        self.state.recognizer.get_tool_calls = Mock(side_effect=lambda text, language: (
            [("light", {"target": allowed[text]})] if text in allowed else [], ""))

    async def test_remote_transcript_cannot_replace_the_room_suggested_by_local_prefixes(self):
        self._two_room_recognizer()
        for language, verb in (("it", "accendi"), ("en", "turn on")):
            with self.subTest(language=language):
                if language == "en":
                    self.runtime.config = SttConfig(SttProfile(kind="wyoming"), SttProfile(
                        kind="api", endpoint="https://api.openai.com/v1", model="gpt-transcribe",
                        api_key="synthetic-key"))
                self.provider.reset_mock(side_effect=True)
                self.provider.side_effect = [verb, "cucina"]
                readings = disagree(f"{verb} studo", f"{verb} stud", language)
                first = await self.say(readings, session=language, preview=True, language=language)
                self.assertEqual(first.kind, "clarify")
                self.provider.assert_not_awaited()
                plan = await self.say(readings, "b", language, preview=True, language=language)
                self.assertEqual(self.provider.await_count, 2)
                self.assertEqual(plan.issues, ["clarification-conflict"])
                self.assertIn("confirm the room" if language == "en" else "confermare la stanza", plan.text)
                self.assertFalse(plan.calls or plan.targets)
                self.state.recognizer.get_tool_calls.assert_not_called()
                self.assertEqual(self.runtime.vault.size, 0)
        self.state.hass.call_service.assert_not_awaited()

    async def test_conflicting_prefixes_block_release_of_either_recording(self):
        self._two_room_recognizer()
        self.provider.side_effect = lambda profile, recording, fmt, language: (
            "accendi" if recording == self.first else "studio")
        for i, (initial, reply) in enumerate((
            (disagree(), disagree("accendi cucin", "accendi cucino")),
            (disagree(), disagree("accendi stud", "accendi cucin")),
            (disagree("accendi stud", "accendi cucin"), disagree()),
            (disagree(), "accendi cucina"),
        )):
            with self.subTest(case=i):
                session = f"conflict{i}"
                first = await self.say(initial, session=session, preview=True)
                self.assertFalse(first.calls)
                if i == 2:
                    self.assertEqual(self.runtime.vault.size, 0)
                    self.assertIn("confermare la stanza", first.text)
                plan = await self.say(reply, "b", session, preview=True)
                self.assertFalse(plan.calls or plan.targets)
                if i != 2:
                    self.assertIn("confermare la stanza", plan.text)
                self.assertEqual(self.runtime.vault.size, 0)
        self.provider.assert_not_awaited()
        self.state.recognizer.get_tool_calls.assert_not_called()
        self.state.hass.call_service.assert_not_awaited()

    async def test_truncated_compound_room_does_not_authorize_its_shorter_neighbor(self):
        self._two_room_recognizer()
        self.state.tools["light"].name_map["target"]["Studio Hobby"] = ["light.hobby"]
        readings = disagree("accendi studio hobbi", "accendi studio hobb")
        first = await self.say(readings, preview=True)
        self.assertEqual(first.kind, "clarify")
        self.assertEqual(self.runtime.vault.size, len(self.first))
        plan = await self.say("accendi studio", "b", preview=True)
        self.assertEqual(plan.issues, ["clarification-conflict"])
        self.assertIn("confermare la stanza", plan.text)
        self.assertFalse(plan.calls or plan.targets)
        self.provider.assert_not_awaited()
        self.state.recognizer.get_tool_calls.assert_not_called()

    async def test_missing_letters_cannot_hide_a_conflicting_room(self):
        self._two_room_recognizer()
        names = self.state.tools["light"].name_map["target"]
        names["Office"] = ["light.office"]
        names["Studio Hobby"] = ["light.hobby"]
        for i, (lang, a, b, reply) in enumerate((
            ("en", "turn on the ofice light", "turn on the offce light", "turn on the studio light"),
            ("it", "accendi la luce in cuina", "accendi la luce in cucna", "accendi studio"),
            ("it", "accendi studio hob", "accendi studio ho", "accendi studio"),
        )):
            with self.subTest(initial=a):
                first = await self.say(disagree(a, b, lang), session=str(i), language=lang, preview=True)
                self.assertEqual(first.kind, "clarify")
                plan = await self.say(reply, "b", str(i), language=lang, preview=True)
                self.assertEqual(plan.issues, ["clarification-conflict"])
                self.assertFalse(plan.calls or plan.targets)
                self.assertEqual(self.runtime.vault.size, 0)
        self.provider.assert_not_awaited()

    async def test_english_truncated_command_retries_in_english_and_keeps_the_room(self):
        self._two_room_recognizer()
        first = await self.say(disagree("turn on studio", "turn on stud", "en"), language="en", preview=True)
        self.assertIn("repeat the full command", first.text)
        self.assertFalse(first.calls)
        self.provider.assert_not_awaited()
        self.provider.side_effect = ["turn on", "switch on the studio light"]
        plan = await self.say(disagree("switch on the studo light", "switch on the stud light", "en"),
                              "b", language="en", preview=True)
        self.assertEqual(plan.kind, "action", plan.issues)
        self.assertEqual(plan.targets, ("light.studio",))
        self.assertEqual([x.args[1] for x in self.provider.await_args_list], [self.first, self.second])
        self.assertEqual({x.args[3] for x in self.provider.await_args_list}, {"en"})
        self.state.hass.call_service.assert_not_awaited()

    async def test_a_matching_prefix_without_an_exact_fallback_target_cannot_act(self):
        self._two_room_recognizer()
        for language, verb in (("it", "accendi"), ("en", "turn on")):
            with self.subTest(language=language):
                self.provider.reset_mock(side_effect=True)
                self.provider.side_effect = [verb, "stud"]
                readings = disagree(f"{verb} studo", f"{verb} stud", language)
                await self.say(readings, session=language, language=language)
                plan = await self.say(readings, "b", language, language=language)
                self.assertEqual(plan.issues, ["stt-fallback-unresolved"])
                self.assertIn("room name" if language == "en" else "stanza", plan.text)
                self.assertFalse(plan.calls or plan.targets)
                self.assertEqual(self.provider.await_count, 2)
        self.state.recognizer.get_tool_calls.assert_not_called()
        self.state.hass.call_service.assert_not_awaited()

    async def test_english_heating_prefix_cannot_be_recovered_as_a_light(self):
        self._two_room_recognizer()
        for noun in ("radiator", "heating"):
            with self.subTest(noun=noun):
                readings = disagree(f"turn on the {noun} in studo", f"turn on the {noun} in stud", "en")
                self.provider.side_effect = ["turn on", "switch on the studio light"]
                first = await self.say(readings, session=noun, language="en", preview=True)
                self.assertEqual(first.kind, "clarify")
                plan = await self.say(readings, "b", noun, language="en", preview=True)
                self.assertEqual(plan.issues, ["clarification-conflict"])
                self.assertFalse(plan.calls or plan.targets)
                self.assertEqual(self.runtime.vault.size, 0)
        self.state.recognizer.get_tool_calls.assert_not_called()

    async def test_an_existing_clarification_counts_even_if_next_audio_is_uncertain(self):
        self.assertEqual((await self.say("accendi")).kind, "clarify")
        self.provider.assert_not_awaited()
        result = await self.say(disagree("accendi stud", "accendi studio"), "b")
        self.assertEqual(result.kind, "accepted", result.issues)
        self.assertEqual(self.provider.await_count, 2)
        self.state.hass.call_service.assert_awaited_once()

    async def test_negative_cancel_unrelated_and_confirmation_cannot_release_audio(self):
        for i, answer in enumerate(("annulla", "sì", "spegni stud", "come funziona il sole?",
                                    disagree("accendi studio", "non accendere studio"),
                                    disagree("annulla", "accendi studio"),
                                    disagree("spegni studio", "accendi studio"),
                                    disagree("sì", "no"))):
            key = "chat" + str(i)
            await self.say(disagree(), "a"+key, key)
            await self.say(answer, "b"+key, key)
        self.provider.assert_not_awaited()
        self.state.hass.call_service.assert_not_awaited()

    async def test_cannot_use_disputed_action_or_amount_as_anchor(self):
        for i, pair in enumerate((("accendi studio", "spegni studio"),
                                  ("imposta 22 gradi", "imposta 21 gradi"),
                                  ("accendi studio", "non accendere studio"))):
            key = "chat" + str(i)
            first = await self.say(disagree(*pair), "a"+key, key)
            self.assertFalse(first.calls)
            self.assertFalse(self.agent.store.get(key).pending_audio)
            await self.say("lo studio", "b"+key, key)
        self.provider.assert_not_awaited()
        self.state.hass.call_service.assert_not_awaited()

    async def test_disputed_list_never_authorizes_a_partial_action(self):
        first = await self.say(disagree("accendi studio e spegni cucina", "accendi studio"))
        self.assertFalse(first.calls)
        self.assertFalse(self.agent.store.get("one").pending_audio)
        await self.say("sì", "b")
        self.provider.assert_not_awaited()
        self.state.hass.call_service.assert_not_awaited()

    async def test_disagreeing_readings_require_a_complete_repetition(self):
        from test_studio_white import fixture as white_fixture
        from test_room_heating import heating
        self.state = white_fixture()
        self.state.tools.update(heating().tools)
        self.state.stt_runtime = self.runtime
        self.agent = ConversationCoordinator(self.state)
        original = "Imposta la luce bianca e accendi il riscaldamento nello studio"
        equivalent = "Imposta la luce bianca nello studio e accendi il riscaldamento in studio"
        proposed = await self.say(disagree(original, equivalent), preview=True)
        self.assertIn("ripet", proposed.text.casefold())
        self.assertFalse(proposed.calls)
        self.assertEqual(self.runtime.vault.size, 0)
        self.assertFalse((await self.say("Sì", "b", preview=True)).calls)
        result = await self.say(original, "clear", preview=True)
        self.assertEqual(result.targets, ("light.esempio_studio", "studio"))
        await self.say(disagree(original, equivalent), "c", preview=True)
        cancelled = await self.say(disagree("sì", "no"), "d", preview=True)
        self.assertEqual(cancelled.kind, "cancelled")
        for index, other in enumerate((
                equivalent.replace("bianca", "bianca fredda"),
                equivalent.replace("accendi", "spegni"),
                equivalent.replace("in studio", "in studio Hobby"))):
            sid = str(index)
            prompt = await self.say(disagree(original, other), sid + "a", sid, preview=True)
            self.assertNotIn("Confermi", prompt.text)
            self.assertFalse((await self.say("sì", sid + "b", sid, preview=True)).calls)
        self.provider.assert_not_awaited()
        self.state.hass.call_service.assert_not_awaited()

    async def test_retranscribed_pair_cannot_introduce_a_list(self):
        self.provider.side_effect = ["accendi studio e spegni cucina", "accendi studio"]
        await self.say(disagree())
        second = await self.say(disagree("accendi studio", "accendi stud"), "b")
        self.assertEqual(self.provider.await_count, 2)
        self.assertIn("clarification-conflict", second.issues)
        self.state.hass.call_service.assert_not_awaited()

    async def test_conflicting_colors_cannot_be_merged_into_white(self):
        from test_studio_colors import fixture as color_fixture
        self.state = color_fixture()
        self.state.stt_runtime = self.runtime
        self.agent = ConversationCoordinator(self.state)
        self.provider.side_effect = ["accendi luce studio bianca", "luce studio"]
        first = await self.say(disagree("accendi luce studio magenta", "accendi luce studio verde"))
        self.assertFalse(first.calls)
        await self.say("luce studio", "b")
        self.provider.assert_not_awaited()
        self.state.hass.call_service.assert_not_awaited()
        third = await self.say("luce studio magenta", "c")
        self.assertEqual(third.kind, "accepted")
        self.state.hass.call_service.assert_awaited_once()

    async def test_ambiguous_color_answer_does_not_send_clips(self):
        first = await self.say("accendi")
        self.assertEqual(first.kind, "clarify")
        second = await self.say("luce studio magenta o verde", "b")
        self.assertFalse(second.calls)
        self.provider.assert_not_awaited()
        self.state.hass.call_service.assert_not_awaited()

    async def test_uncertain_percentages_need_a_clear_repetition(self):
        from test_light_levels import fixture as level_fixture
        self.state = level_fixture()
        self.state.stt_runtime = self.runtime
        self.agent = ConversationCoordinator(self.state)
        first = await self.say(disagree("accendi studio al 10%", "accendi studio al 20%"))
        self.assertEqual(first.kind, "clarify")
        self.assertFalse(first.calls)
        self.state.hass.call_service.assert_not_awaited()
        second = await self.say("luce studio al 20%", "b")
        self.assertEqual(second.calls[0].variables, {"target": "light.esempio_studio", "luminosita": 20})
        self.provider.assert_not_awaited()
        self.state.hass.call_service.assert_awaited_once()

    async def test_disputed_yes_cannot_replay_a_finished_batch_or_release_audio(self):
        from test_light_levels import fixture as level_fixture
        self.state = level_fixture()
        self.state.hass.check_services = AsyncMock()
        self.state.stt_runtime = self.runtime
        self.agent = ConversationCoordinator(self.state)
        first = await self.say("accendi salone e spegni cucina")
        self.assertEqual(first.kind, "accepted")
        self.assertFalse((await self.say(disagree("sì", "no"), "b")).calls)
        self.assertFalse((await self.say("sì", "c")).calls)
        self.provider.assert_not_awaited()
        self.assertEqual(self.state.hass.call_service.await_count, 2)

    async def test_scope_and_expiry_cannot_send_an_orphan(self):
        await self.say(disagree())
        await self.say(disagree(), "b", preview=True)
        self.assertEqual(self.runtime.vault.size, 0)
        await self.say(disagree(), "c")
        self.runtime.vault.discard("one", "c")
        await self.say(disagree(), "d")
        self.provider.assert_not_awaited()
        self.state.hass.call_service.assert_not_awaited()

    async def test_technical_deferral_and_local_only_retain_wyoming(self):
        self.assertIsNone(decode_views(["Bad prefix", "Ti parlo in italiano. studio"]))
        self.assertEqual(decode_views(["Ciao assistente.", "Ti parlo in italiano."]), "")
        self.provider.side_effect = ["whisper", "whisper"]
        for i, candidate in enumerate((None, disagree())):
            if i:
                self.runtime.config = SttConfig(SttProfile(kind="wyoming"))
            self.engine.try_decode.return_value = candidate
            self.assertEqual(await self.runtime.primary(str(i), "t", self.first, AudioFormat(),
                                                       "it", "chat"), "whisper")
        self.assertTrue(all(x.args[0].kind == "wyoming" for x in self.provider.await_args_list))

    async def test_timeout_keeps_the_pair_local_after_one_api_attempt(self):
        async def offline(profile, audio, fmt, language):
            if profile.kind == "api":
                raise SttUnavailable()
            return "accendi" if audio == self.first else "studio"
        self.provider.side_effect = offline
        await self.say(disagree())
        self.provider.assert_not_awaited()
        answer = await self.say(disagree(), "b", preview=False)
        self.assertEqual(answer.kind, "accepted")
        self.assertEqual(answer.stt["provider"], "wyoming")
        self.assertEqual([x.args[0].kind for x in self.provider.await_args_list],
                         ["api", "wyoming", "wyoming"])
        self.assertEqual(self.runtime.vault.size, 0)

    async def test_no_loop_on_unresolved_or_cancelled_audio(self):
        await self.say(disagree("spegni studio", "accendi studio"))
        result = await self.say(disagree("spegni studio", "accendi studio"), "b")
        self.assertEqual(result.kind, "reply")
        await self.say(disagree(), "c")
        result = await self.say(disagree("anolla", "annolla"), "d")
        self.assertEqual(result.kind, "cancelled")
        self.provider.assert_not_awaited()
        self.state.hass.call_service.assert_not_awaited()

    async def test_a_clear_room_completes_an_agreed_temperature_locally(self):
        from test_room_heating import heating
        state = heating()
        state.stt_runtime = self.runtime
        self.agent = ConversationCoordinator(state)
        first = await self.say(disagree("metti 22 gradi", "metti ventidue gradi"))
        self.assertIn("stanza", first.text)
        next_turn = await self.say("lo studio", "b")
        self.assertEqual(next_turn.kind, "accepted", next_turn.issues)
        self.assertEqual(next_turn.calls[0].variables, {"stanza": "studio", "temperatura": 22})
        self.provider.assert_not_awaited()

    async def test_confirmation_is_not_a_room_and_does_not_release_the_pair(self):
        question = await self.say(disagree("metti 22 gradi", "metti ventidue gradi"))
        self.assertIn("stanza", question.text)
        await self.say("sì", "b")
        self.provider.assert_not_awaited()
        self.state.hass.call_service.assert_not_awaited()

    async def test_recovery_cannot_drop_a_quantity_or_qualifier_from_either_reading(self):
        for i, reading in enumerate(("accendi studio al 30%", "accendi la luce in studio",
                                     "accendi il gruppo studio")):
            with self.subTest(reading=reading):
                key = "chat" + str(i)
                self.provider.side_effect = ["accendi", "studio"]
                await self.say(disagree("accendi studio", reading), "a"+key, key)
                plan = await self.say(disagree("accendi stud", "accendi studio"), "b"+key, key)
                self.assertIn("clarification-conflict", plan.issues)
                self.state.hass.call_service.assert_not_awaited()

    async def test_partial_api_response_cannot_be_overwritten_by_a_local_retry(self):
        self.provider.side_effect = ["non accendere", SttUnavailable(), "accendi", "studio"]
        await self.say(disagree())
        answer = await self.say(disagree(), "b")
        self.assertEqual(answer.kind, "reply")
        self.assertEqual(self.provider.await_count, 2)
        self.state.hass.call_service.assert_not_awaited()

    async def test_confirmed_ventitre_matches_digits_in_both_recordings(self):
        from test_room_heating import heating
        state = heating()
        state.stt_runtime = self.runtime
        self.agent = ConversationCoordinator(state)
        spoken = "metti la valvola dello studio a ventitré gradi."
        pair = disagree(spoken.replace("ventitré", "23"), spoken)
        self.provider.side_effect = [spoken, spoken]
        self.assertEqual((await self.say(pair, preview=True)).kind, "clarify")
        self.provider.assert_not_awaited()
        plan = await self.say(pair, "b", preview=True)
        self.assertEqual(plan.kind, "action", plan.issues)
        self.assertEqual(plan.calls[0].variables, {"stanza": "studio", "temperatura": 23})
        state.hass.call_service.assert_not_called()

    async def test_cloud_cannot_reverse_an_explicit_local_action(self):
        await self.say(disagree("accendi in studio", "accendi studio"))
        self.provider.side_effect = ["spegni studio", "studio"]
        second = await self.say(disagree("accendi stud", "accendi studio"), "b")
        self.assertIn("clarification-conflict", second.issues)
        self.state.hass.call_service.assert_not_awaited()

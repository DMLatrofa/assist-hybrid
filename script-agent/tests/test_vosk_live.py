"""Exercise the audio handoff, the coordinator and the normal validation boundary."""
import asyncio
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock

from conversation import ConversationCoordinator
from italian_stt import Disagreement, decode_views
from stt import AudioFormat, SttConfig, SttProfile, SttRuntime
from test_room_heating import heating
from test_room_lights import setup_verified_lights
from vosk_shadow import Observer


class LiveTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.state = setup_verified_lights()
        self.command = "spegni studio"
        self.report = dict(status="candidate", confidence=1., text=self.command, ms=111)
        self.vosk = AsyncMock(side_effect=lambda audio: self.report.copy())
        self.vosk.commands = ["accendi studio", self.command, "spegni termosifone studio",
                              "spegni studio hobby", "spegni cucina", "accendi cucina"]
        self.engine = SimpleNamespace(try_decode=AsyncMock(return_value="Spendi studio."))
        self.provider = AsyncMock(return_value="Testo libero")
        self.runtime = SttRuntime(SttConfig(SttProfile("wyoming")), provider=self.provider,
                                  accelerator=self.engine, observer=Observer(self.vosk))
        self.runtime.simple_enabled = True
        self.addCleanup(self.runtime.audio_debug.stop)
        self.number = 0

    async def hear(self, *, trial=False, lang="it", duration=2, revision=True):
        self.number += 1
        self.turn = f"t{self.number}"
        return await self.runtime.primary(
            self.turn, self.turn, b"ab"*(16000*duration), AudioFormat(), lang, "house",
            revision=getattr(self.state, "configuration_revision", 0) if revision else None, trial=trial,
            debug_epoch=self.runtime.audio_debug.epoch())

    async def plan(self, text):
        self.state.stt_runtime = self.runtime
        return await ConversationCoordinator(self.state).handle(
            "house", text, "it", turn_id=self.turn, audio_token=self.turn, dry_run=True)

    async def test_rephrasing_cannot_override_the_bound_transcript(self):
        self.assertEqual(await self.hear(), self.command)
        plan = await self.plan("Puoi spegnere studio?")
        self.assertEqual((plan.kind, plan.issues), ("clarify", ["stt-disagreement"]))

    async def test_vosk_and_parakeet_overlap_and_dispatch_only_verified_lamp(self):
        started = asyncio.Event()
        async def predict(audio):
            started.set()
            return self.report.copy()
        self.vosk.side_effect = predict
        async def free(audio, **kwargs):
            await asyncio.wait_for(started.wait(), .4)
            return "Spendi studio."
        self.engine.try_decode.side_effect = free
        text = await self.hear()
        self.assertEqual(text, self.command)
        plan = await self.plan(text)
        self.assertEqual(plan.kind, "action")
        self.assertEqual(plan.stt["primary"], "vosk")
        self.assertEqual([c.variables for c in plan.calls], [{"target":"light.esempio_studio", "action":"off"}])
        self.assertNotIn("studio", str(self.runtime.diagnostics))
        self.assertFalse(self.runtime.audio_debug.snapshot()["items"])
        self.state.hass.call_service.assert_not_called()

    async def test_each_contradiction_blocks_before_any_planning(self):
        for other in ("Accendi studio", "Spegni studio Hobby", "Spegni cucina", "Spegni studio?",
                      "Non spegnere lo studio", "Spegni studio tra dieci minuti",
                      "Spegni studio e cucina", "Spegni termosifone studio",
                      Disagreement(("spegni studio", "accendi studio"))):
            with self.subTest(other=other):
                self.engine.try_decode.return_value = other
                text = await self.hear()
                self.assertEqual(text, "[Audio poco chiaro]")
                plan = await self.plan(text)
                self.assertEqual(plan.kind, "clarify")
                self.assertFalse(plan.calls)
                self.assertNotIn(self.turn, self.runtime.vault.records)
        self.provider.assert_not_awaited()

    async def test_negation_in_restricted_reading_also_blocks_simple_action(self):
        self.report.update(text="non spegnere studio", status="outside")
        self.engine.try_decode.return_value = self.command
        self.assertEqual((await self.plan(await self.hear())).kind, "clarify")

    async def test_qualified_room_is_never_shortened(self):
        self.report.update(text="spegni studio hobby")
        self.engine.try_decode.return_value = "Spegni studio"
        self.assertEqual((await self.plan(await self.hear())).kind, "clarify")
        self.engine.try_decode.return_value = "Spegni studio Obby"
        self.assertEqual((await self.plan(await self.hear())).targets, ("light.esempio_hobby",))

    async def test_pauses_only_for_complete_studio_hobby_commands(self):
        self.vosk.commands.append("accendi studio hobby")
        for verb, action, views in (
                ("accendi", "on", ("", "Accendi studio, Obby.")),
                ("spegni", "off", ("Spegni studio Obby.", "Spegni, studio, Obby.")),
                ("spegni", "off", ("Spegni, studio Hobby.", ""))):
            self.report["text"] = verb + " studio hobby"
            self.engine.try_decode.return_value = Disagreement(views)
            plan = await self.plan(await self.hear())
            self.assertEqual(plan.targets, ("light.esempio_hobby",))
            self.assertEqual(plan.calls[0].variables["action"], action)
        self.state.hass.call_service.assert_not_called()

    async def test_in_studio_obby_with_and_without_asr_pause(self):
        self.vosk.commands.append("accendi studio hobby")
        for verb, action, reading in (
                ("spegni", "off", Disagreement(("Spegni studio Obby.", "Spegni in studio, Obby."))),
                ("spegni", "off", "Spegni in studio Obby"),
                ("spegni", "off", "Spegni in studio, Hobby."),
                ("accendi", "on", "Accendi, in studio, Obby.")):
            with self.subTest(reading=reading):
                self.report["text"] = verb + " studio hobby"
                self.engine.try_decode.return_value = reading
                plan = await self.plan(await self.hear())
                self.assertEqual(plan.kind, "action")
                self.assertEqual(plan.stt["primary"], "vosk")
                self.assertEqual([c.variables for c in plan.calls],
                                 [{"target": "light.esempio_hobby", "action": action}])
        self.state.hass.call_service.assert_not_called()

    async def test_pause_must_not_hide_a_different_room_or_instruction(self):
        for command, reading in (
                ("spegni studio", "Spegni in studio, Obby."),
                ("spegni studio hobby", "Spegni in studio, Obby e cucina."),
                ("spegni studio hobby", "Spegni in studio, Obby?"),
                ("spegni studio hobby", "Non spegnere in studio, Obby."),
                ("spegni studio hobby", "Accendi in studio, Obby."),
                ("spegni studio hobby", Disagreement(("Spegni in studio, Obby.", "Spegni studio."))),
                ("spegni studio", "Spegni studio, Obby."),
                ("spegni studio hobby", "Spegni studio, Obby e cucina."),
                ("spegni studio hobby", "Accendi, studio Obby."),
                ("spegni studio hobby", "Spegni, studio, Obby?"),
                ("spegni studio hobby", "Non spegnere, studio Obby."),
                ("spegni studio hobby", "Spegni, studio Obi."),
                ("spegni cucina", "Spegni, cucina.")):
            self.report["text"] = command
            self.engine.try_decode.return_value = reading
            self.assertEqual(await self.hear(), "[Audio poco chiaro]")

    async def test_single_supplemental_view_requires_exact_vosk_match(self):
        self.state = heating()
        self.report["text"] = "spegni riscaldamento studio"
        self.vosk.commands.append(self.report["text"])
        for views in (("Spegni riscaldamento studio.", ""), ("", "Spegni riscaldamento studio.")):
            self.engine.try_decode.side_effect = ["", Disagreement(views)]
            plan = await self.plan(await self.hear())
            self.assertEqual(plan.stt["primary"], "vosk")
            self.assertEqual(plan.calls[0].variables, {"stanza": "studio", "action": "off"})
            self.assertEqual(self.engine.try_decode.await_args.kwargs["profile"], "speech_check")
        self.state.hass.call_service.assert_not_called()

    async def test_supplemental_view_cannot_rely_on_fuzzy_or_contradictory_evidence(self):
        for reading in ("Spendi studio.", "Spegni lo studio.", "Spegni studio Hobby.",
                        "Accendi studio.", "Non spegnere studio.", "Spegni studio?", ""):
            self.engine.try_decode.side_effect = ["", Disagreement(("", reading))]
            self.assertEqual(await self.hear(), "[Audio poco chiaro]")
        self.engine.try_decode.side_effect = ["", Disagreement(("Spegni studio.", "Accendi studio."))]
        self.assertEqual(await self.hear(), "[Audio poco chiaro]")
        self.provider.assert_not_awaited()

    async def test_radiator_must_remain_room_control(self):
        self.state = heating()
        self.report.update(text="spegni termosifone studio")
        self.engine.try_decode.return_value = Disagreement(
            ("Spendite il musicone studio.", "Spendita il musicone studio."))
        plan = await self.plan(await self.hear())
        self.assertEqual(plan.stt["primary"], "vosk")
        self.assertEqual([c.variables for c in plan.calls], [{"stanza":"studio", "action":"off"}])
        self.state.hass.call_service.assert_not_called()

    async def test_reject_modified_text_or_changed_revision(self):
        await self.hear()
        self.assertFalse((await self.plan("accendi cucina")).calls)
        text = await self.hear()
        self.state.configuration_revision += 1
        self.assertFalse((await self.plan(text)).calls)

    async def test_empty_needs_positive_evidence_and_unavailable_never_assumes_agreement(self):
        self.engine.try_decode.side_effect = ["", "Spegni studio.", "", "", None]
        self.assertEqual(await self.hear(), self.command)
        self.assertEqual(await self.hear(), "[Audio poco chiaro]")
        self.assertEqual(await self.hear(), "Testo libero")

    async def test_preserve_free_speech_without_usable_candidate(self):
        self.engine.try_decode.return_value = "Spegni studio e accendi cucina"
        for changes in (dict(status="outside", text="spegni studio accendi cucina"),
                        dict(status="extra"), dict(confidence=.8), dict(text="spegni casa"),
                        dict(status="busy"), dict(status="error")):
            saved = self.report.copy()
            self.report.update(changes)
            self.assertEqual(await self.hear(), "Spegni studio e accendi cucina")
            self.report = saved

    async def test_no_redecode_for_debug_and_no_active_decision_in_trial(self):
        self.runtime.audio_debug.start()
        self.assertEqual(await self.hear(), self.command)
        self.assertEqual(await self.hear(trial=True), "")
        await self.runtime.observer.task
        items = self.runtime.audio_debug.snapshot()["items"]
        self.assertEqual([item["provider"] for item in items], ["parakeet","vosk"])
        self.assertEqual(items[1]["vosk"]["text"], self.command)
        self.assertEqual(self.vosk.await_count, 2)

    async def test_disabled_long_non_italian_unbound_and_api_skip_active_vosk(self):
        self.runtime.simple_enabled = False
        self.assertEqual(await self.hear(), "Spendi studio.")
        self.runtime.simple_enabled = True
        self.assertEqual(await self.hear(duration=6), "Spendi studio.")
        self.assertEqual(await self.hear(revision=False), "Spendi studio.")
        self.assertEqual(await self.hear(lang="en"), "Testo libero")
        self.runtime.config = SttConfig(SttProfile("api"))
        self.assertEqual(await self.hear(), "Testo libero")
        self.vosk.assert_not_awaited()

    async def test_busy_or_failed_vosk_does_not_hold_up_free_speech(self):
        release = asyncio.Event()
        async def slow(audio):
            await release.wait()
            raise RuntimeError("private")
        self.vosk.side_effect = slow
        try:
            self.assertEqual(await asyncio.wait_for(self.hear(), .75), "Spendi studio.")
            self.assertEqual(await asyncio.wait_for(self.hear(), .75), "Spendi studio.")
            self.assertEqual(self.vosk.await_count, 1)
        finally:
            release.set()
            if self.runtime.observer.task:
                await self.runtime.observer.task

    async def test_one_empty_view_only_usable_with_independent_evidence(self):
        views = ["Ciao assistente. Spegni in cucina.", "Ti parlo in italiano."]
        self.assertIsNone(decode_views(views))
        self.engine.try_decode.return_value = decode_views(views, partial=True)
        self.report["text"] = "spegni cucina"
        self.assertEqual(await self.hear(), "spegni cucina")
        self.report["status"] = "outside"
        self.assertEqual(await self.hear(), "Testo libero")

    async def test_partial_radiator_question_requires_matching_session_and_yes(self):
        for answer in ("sì", "no"):
            self.state = heating()
            self.report.update(status="outside", text="bagno termosifone studio")
            self.engine.try_decode.return_value = Disagreement(
                ("Spendi il termosifone dallo studio.", ""))
            self.state.stt_runtime = self.runtime
            agent = ConversationCoordinator(self.state)
            plan = await agent.handle("house", await self.hear(), "it", turn_id=self.turn,
                                      audio_token=self.turn, dry_run=True)
            self.provider.assert_not_awaited()
            self.assertEqual(plan.kind, "clarify")
            self.assertEqual(plan.text, "Vuoi spegnere il riscaldamento in Studio?")
            self.assertFalse(plan.calls)
            other = await agent.handle("unrelated", "sì", "it", dry_run=True)
            self.assertFalse(other.calls)
            follow = await agent.handle("house", answer, "it", dry_run=True)
            expected = [{"stanza": "studio", "action": "off"}] if answer == "sì" else []
            self.assertEqual([c.variables for c in follow.calls], expected)
            self.state.hass.call_service.assert_not_called()

    async def test_partial_radiator_hint_is_not_a_general_fuzzy_command(self):
        self.state = heating()
        self.report.update(status="outside", text="bagno termosifone studio")
        for text in ("Non spendi il termosifone dallo studio", "Spendi studio",
                     "Spendi il termosifone dallo studio e cucina", "Spendi il termosifone",
                     "Spendi il termosifone dello studio?", "Spendi il termosifone dello studio domani",
                     "Spendi il termosifone della cucina", "Spendi la luce dello studio"):
            self.engine.try_decode.return_value = Disagreement(("", text))
            self.assertEqual(await self.hear(), "Testo libero", text)
        self.report.update(status="candidate", text="accendi cucina")
        self.engine.try_decode.return_value = Disagreement(("", "Spendi il termosifone dallo studio."))
        self.assertNotEqual(await self.hear(), "accendi cucina")

    async def test_partial_radiator_hint_never_dispatches_even_with_a_candidate(self):
        self.state = heating()
        self.report.update(status="candidate", text="spegni termosifone studio")
        self.engine.try_decode.return_value = Disagreement(("", "Spendi termosifone studio"))
        plan = await self.plan(await self.hear())
        self.assertEqual(plan.kind, "clarify")
        self.assertFalse(plan.calls)
        for text in ("non termosifone studio", "termosifone studio hobby", "luce studio"):
            self.report.update(status="outside", text=text)
            self.assertEqual(await self.hear(), "Testo libero")

    async def test_local_secondary_radiator_error_also_needs_confirmation(self):
        self.state = heating()
        self.report.update(status="outside", text="bagno termosifone studio")
        self.engine.try_decode.return_value = None
        self.provider.return_value = "Spende il termosicone dello studio."
        plan = await self.plan(await self.hear())
        self.assertEqual(plan.kind, "clarify")
        self.assertIn("spegnere il riscaldamento in Studio", plan.text)
        self.assertFalse(plan.calls)

    async def test_near_miss_requires_exact_second_view(self):
        self.state = heating()
        self.report["text"] = "spegni termosifone studio"
        self.engine.try_decode.return_value = Disagreement(
            ("Spegni termosifone studio.", "Segni termosifone studio."))
        self.assertEqual(await self.hear(), "spegni termosifone studio")
        self.engine.try_decode.return_value = "Segni termosifone studio."
        self.assertEqual(await self.hear(), "[Audio poco chiaro]")

    async def test_conflict_with_secondary_wyoming_does_not_execute(self):
        self.engine.try_decode.return_value = None
        self.provider.return_value = "Accendi studio."
        self.assertEqual((await self.plan(await self.hear())).kind, "clarify")

    async def test_low_confidence_cannot_hide_opposite_action(self):
        self.report["confidence"] = .92
        self.engine.try_decode.return_value = "Accendi studio."
        self.assertEqual((await self.plan(await self.hear())).kind, "clarify")

    async def test_candidate_with_unspoken_clause_or_other_room_is_rejected(self):
        for reading in ("Accendi studio nera.", "Accendi studio Hobby fra cinque minuti"):
            self.engine.try_decode.return_value = reading
            self.report["text"] = "accendi studio hobby"
            self.vosk.commands.append("accendi studio hobby")
            self.assertEqual((await self.plan(await self.hear())).kind, "clarify")

    async def test_live_worker_stays_warm_but_has_no_samples(self):
        from vosk_shadow import Observer
        self.vosk.side_effect = lambda _: {"status":"empty"}
        await self.runtime.observer.warm()
        self.assertTrue(self.vosk.keep_warm is True)
        self.assertFalse(self.runtime.audio_debug.snapshot()["items"])
        self.assertFalse(self.runtime.vault.records)

    async def test_silence_artifacts_do_not_become_clarifications(self):
        for reading in ("Sottotitoli a cura di QTSS", "..."):
            self.engine.try_decode.return_value = reading
            self.assertEqual(await self.hear(), "")

    async def test_preserve_complete_free_command_if_name_has_article_and_room(self):
        self.engine.try_decode.return_value = "Spegni la luce dello studio."
        self.assertEqual(await self.hear(), "Spegni la luce dello studio.")
        self.engine.try_decode.return_value = "Spegni la luce dello studio Hobby."
        self.assertEqual(await self.hear(), "[Audio poco chiaro]")

    async def test_conflict_detected_when_wyoming_adds_article(self):
        self.engine.try_decode.return_value = None
        self.provider.return_value = "Accendi la luce dello studio."
        self.assertEqual(await self.hear(), "[Audio poco chiaro]")

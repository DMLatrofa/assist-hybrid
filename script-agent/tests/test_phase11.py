"""Italian light follow-ups and ephemeral offline comparisons."""
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock

from audio_debug import AudioDebug
from conversation import ConversationCoordinator
from hass_api import SatelliteInfo
from italian_stt import Disagreement, ItalianSTT
from stt import AudioFormat, SttConfig, SttProfile, SttRuntime
from test_named_devices import KITCHEN, VERANDA
from test_phase6_release_candidate import ADMIN_TOKEN, AUTH, FIXTURE
from test_room_lights import configure
from test_studio_white import fixture
from web_server import make_web_server


class MissingRoom(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.state = fixture()
        self.agent = ConversationCoordinator(self.state)

    async def say(self, text, sid="one"):
        return await self.agent.handle(sid, text, "it", dry_run=True)

    async def test_short_answer_only_uses_the_verified_light_without_the_model(self):
        for i, (answer, target) in enumerate((("Lo studio.", "light.esempio_studio"), ("La cucina", KITCHEN),
                                            ("Studio Hobby", "light.esempio_hobby"), ("In studio", "light.esempio_studio"))):
            first = await self.say("Spegni la luce.", str(i))
            self.assertEqual(first.kind, "clarify")
            self.assertFalse(first.calls)
            second = await self.say(answer, str(i))
            self.assertEqual([c.variables for c in second.calls], [{"target":target, "action":"off"}])
        self.state.recognizer.get_tool_calls_with_history.assert_not_called()
        self.state.hass.call_service.assert_not_called()

    async def test_respects_configured_preference_on_bare_room(self):
        configure(self.state, "cucina", VERANDA, ["cucina", "zona pranzo"])
        for room in ("la cucina", "zona pranzo"):
            await self.say("Accendi luce", room)
            answer = await self.say(room, room)
            self.assertEqual(answer.targets, (VERANDA,))
            self.assertEqual(answer.calls[0].variables["action"], "on")

    async def test_no_carry_over_after_interruption_or_different_chat(self):
        await self.say("Spegni la luce")
        self.assertFalse((await self.say("Lo studio", "other")).calls)
        await self.say("Annulla")
        self.assertFalse((await self.say("Lo studio")).calls)
        for reply in ("studio o cucina", "non la cucina", "studio?", "sì", "studio e cucina"):
            await self.say("Spegni la luce", reply)
            self.assertFalse((await self.say(reply, reply)).calls, reply)
        await self.say("Spegni la luce", "new")
        plan = await self.say("Accendi cucina", "new")
        self.assertEqual(plan.targets, (KITCHEN,))
        self.assertEqual(plan.calls[0].variables["action"], "on")

    async def test_confirmation_does_not_cross_microphones_or_use_removed_lamp(self):
        await self.say("Accendi la luce")
        other = await self.agent.handle("one", "lo studio", "it", dry_run=True,
                                        satellite=SatelliteInfo(entity_id="assist_satellite.other"))
        self.assertFalse(other.calls)
        del self.state.hass_info.entities["light.esempio_studio"]
        self.assertFalse((await self.say("lo studio")).calls)
        self.state.hass.call_service.assert_not_called()

    async def test_a_clear_spoken_room_consumes_the_pair_without_api(self):
        provider = AsyncMock(side_effect=AssertionError("unexpected external transcription"))
        speech = AsyncMock()
        speech.try_decode.side_effect = ["Spegni la luce.", "Lo studio."]
        runtime = SttRuntime(SttConfig(SttProfile(kind="wyoming"),
                                       SttProfile(kind="api", protocol="deepseek")),
                             provider=provider, accelerator=speech)
        self.state.stt_runtime = runtime
        results = []
        for turn in ("first", "second"):
            text = await runtime.primary(turn, turn, bytes(16000), AudioFormat(), "it", "chat",
                                         revision=self.state.configuration_revision)
            results.append(await self.agent.handle("chat", text, "it", turn_id=turn,
                                                   audio_token=turn, dry_run=True))
        self.assertEqual(results[0].kind, "clarify")
        self.assertEqual(results[1].targets, ("light.esempio_studio",))
        self.assertEqual(runtime.vault.size, 0)
        provider.assert_not_awaited()
        self.state.hass.call_service.assert_not_called()


class UncertainSwitchOff(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.state = fixture()
        self.engine = AsyncMock()
        self.cloud = AsyncMock(side_effect=AssertionError("unexpected external transcription"))
        self.runtime = SttRuntime(SttConfig(SttProfile(kind="wyoming"),
                                           SttProfile(kind="api", protocol="deepseek")),
                                  provider=self.cloud, accelerator=self.engine)
        self.state.stt_runtime = self.runtime
        self.agent = ConversationCoordinator(self.state)
        self.seq = 0

    async def say(self, value, session="mic"):
        self.seq += 1
        turn = str(self.seq)
        self.engine.try_decode.return_value = value
        text = await self.runtime.primary(turn, turn, bytes(16000), AudioFormat(), "it", session,
                                          revision=self.state.configuration_revision)
        return await self.agent.handle(session, text, "it", turn_id=turn,
                                       audio_token=turn, dry_run=True)

    def tearDown(self):
        self.state.hass.call_service.assert_not_called()
        self.cloud.assert_not_awaited()

    async def test_same_room_and_spend_only_propose_switching_off(self):
        question = await self.say(Disagreement(("Spegni in studio.", "Spend in studio.")))
        self.assertIn("spegnere", question.text)
        self.assertIn("studio", question.text.lower())
        self.assertFalse(question.calls)
        self.assertEqual(self.runtime.vault.size, 0)
        final = await self.say("sì")
        self.assertEqual([c.variables for c in final.calls], [{"action":"off","target":"light.esempio_studio"}])

    async def test_room_completes_the_question_but_never_confirms_the_verb(self):
        question = await self.say(Disagreement(("Spendi luce.", "Spegni luce.")))
        self.assertIn("stanza", question.text)
        self.assertFalse(question.calls)
        proposal = await self.say("Lo studio.")
        self.assertFalse(proposal.calls)
        self.assertIn("spegnere", proposal.text)
        self.assertIn("studio", proposal.text.lower())
        final = await self.say("sì")
        self.assertEqual([c.variables for c in final.calls], [{"action":"off","target":"light.esempio_studio"}])

    async def test_incomplete_correction_never_accepts_yes_or_a_negation_as_room(self):
        for i, reply in enumerate(("Sì", "No", "Non lo studio", "studio e cucina", "studio?")):
            await self.say(Disagreement(("Spegni la luce", "Spendi la luce")), str(i))
            self.assertFalse((await self.say(reply,str(i))).calls)
            self.assertFalse((await self.say("sì",str(i))).calls)

    async def test_no_proposal_if_readings_differ_on_target_or_polarity(self):
        for other in ("Accendi in studio", "Spend in studio Hobby", "non spend in studio",
                      "spendi in cucina", "spendi 20 euro", "spendi in studio?"):
            q = await self.say(Disagreement(("Spegni in studio", other)), str(self.seq))
            self.assertFalse(q.calls)
            self.assertIsNone(q._suggestion)

    async def test_misheard_article_still_requires_verified_lamp_and_consent(self):
        question = await self.say("Spendi il cucina.")
        self.assertIn("spegnere", question.text)
        self.assertFalse(question.calls)
        final = await self.say("sì")
        self.assertEqual([c.variables for c in final.calls], [{"target":KITCHEN,"action":"off"}])

    async def test_plural_radiator_misreading_is_only_a_question(self):
        from test_room_heating import heating
        self.state = heating()
        self.state.stt_runtime = self.runtime
        self.agent = ConversationCoordinator(self.state)
        question = await self.say(Disagreement(("Spegnete il musifone studio.",
                                                "Spegnete il musifone in studio.")))
        self.assertIn("spegnere il riscaldamento", question.text)
        self.assertFalse(question.calls)
        final = await self.say("sì")
        self.assertEqual([c.variables for c in final.calls], [{"stanza":"studio","action":"off"}])


class OfflineComparison(unittest.TestCase):
    def setUp(self):
        self.debug = AudioDebug()
        self.addCleanup(self.debug.stop)
        self.debug.start(trial=True)
        self.pcm = b"\x04\x10" * 8000
        self.decoder = ItalianSTT(self.decode)
        self.addCleanup(self.decoder.close)
        self.runtime = SimpleNamespace(audio_debug=self.debug, accelerator=self.decoder,
                                       provider=AsyncMock(side_effect=AssertionError("network")))
        state = SimpleNamespace(stt_runtime=self.runtime, session_ttl=900, session_turns=12,
                                recognizer=SimpleNamespace(ready=True))
        self.client = make_web_server(state, FIXTURE, admin_token=ADMIN_TOKEN).test_client()
        self.path = "/diagnostics/audio"
        self.headers = dict(AUTH, **{"X-Admin-CSRF":self.client.get(
            "/diagnostics", headers=AUTH).headers["X-Admin-CSRF"]})
        self.key = self.example()
        self.stop_on_decode = False

    def example(self, reference="Spegni studio", text="Spendi studio"):
        self.debug.capture(self.debug.epoch(), "session", "turn", self.pcm, text, {})
        key = self.debug.snapshot()["items"][0]["id"]
        self.debug.annotate(key, reference)
        return key

    def decode(self, audio, *, profile):
        if self.stop_on_decode:
            self.debug.stop()
        if audio != self.pcm:
            raise ValueError()
        return {"raw":"Spendi studio", "gain":Disagreement(("spegni", "accendi")),
                "live":"Spegni STUDIO."}[profile]

    def compare(self, key, headers=None):
        return self.client.post(self.path, headers=self.headers if headers is None else headers,
                                json={"action":"compare","id":key})

    def test_compare_three_local_profiles_only_on_reviewed_sample(self):
        self.assertEqual(self.compare(self.key, {}).status_code, 401)
        self.assertEqual(self.compare(self.key, AUTH).status_code, 403)
        res = self.compare(self.key)
        self.assertEqual(res.status_code, 200)
        self.assertEqual(res.headers["Cache-Control"], "no-store")
        runs = res.json["profiles"]
        self.assertEqual([runs[k]["errors"] for k in ("raw","gain","live")], [1,2,0])
        self.assertEqual(runs["gain"]["status"], "disagreement")
        self.assertEqual(runs["live"]["text"], "Spegni STUDIO.")
        self.assertTrue(all(v["ms"] >= 0 for v in runs.values()))
        self.assertEqual(self.debug.snapshot()["items"][0]["transcript"], "Spendi studio")
        self.runtime.provider.assert_not_awaited()
        self.assertNotIn(b"Spendi", self.client.get("/diagnostics.json", headers=AUTH).data)

    def test_no_replay_after_expiration_or_without_local_engine(self):
        self.assertEqual(self.compare(self.example("")).status_code, 409)
        self.assertEqual(self.compare("gone").status_code, 404)
        self.runtime.accelerator = None
        self.assertEqual(self.compare(self.key).status_code, 409)
        self.runtime.accelerator = self.decoder
        self.stop_on_decode = True
        res = self.compare(self.key)
        self.assertEqual(res.status_code, 404)
        self.assertNotIn(b"Spendi", res.data)
        self.runtime.provider.assert_not_awaited()

    def test_gain_only_pass_keeps_edges_and_original_entries(self):
        import numpy as np
        from italian_stt import _prepare_pcm
        pcm = np.zeros(48000, dtype=np.float32)
        pcm[16000:32000] = 0.007
        np.testing.assert_array_equal(_prepare_pcm(pcm, trim=False), pcm * 8)
        self.assertLess(len(_prepare_pcm(pcm)), len(pcm))

    def test_preview_boost_preserves_source_and_never_clips(self):
        import struct
        def listen(pcm):
            self.debug.capture(self.debug.epoch(), "session", "loud", pcm, "", {})
            key = self.debug.snapshot()["items"][0]["id"]
            path = self.path+"/"+key+".wav"
            res = self.client.get(path+"?listen=boost",headers=AUTH)
            self.assertEqual(self.client.get(path,headers=AUTH).data[44:],pcm)
            self.assertEqual(res.headers["Cache-Control"],"no-store")
            return res.data[44:]
        self.assertEqual(listen(struct.pack("<hh",250,-200)),struct.pack("<hh",4000,-3200))
        loud = struct.pack("<hh",-32768,32000)
        self.assertEqual(listen(loud),loud)
        self.assertEqual(listen(bytes(400)),bytes(400))
        self.assertLessEqual(max(struct.unpack("<hh",listen(struct.pack("<hh",4000,-3000)))),26000)

    def test_changed_reference_is_not_scored_against_an_old_comparison(self):
        def reannotate(audio, *, profile):
            self.debug.annotate(self.key, "Spegni cucina")
            return "Spegni studio"
        self.runtime.accelerator = ItalianSTT(reannotate)
        self.addCleanup(self.runtime.accelerator.close)
        self.assertEqual(self.compare(self.key).status_code, 409)

    def test_an_active_transcription_cannot_queue_replay_or_trigger_an_api(self):
        import threading
        active = threading.Event()
        release = threading.Event()
        def wait_for_release(audio):
            active.set()
            release.wait(5)
        engine = ItalianSTT(wait_for_release)
        self.addCleanup(engine.close)
        self.runtime.accelerator = engine
        import asyncio
        thread = threading.Thread(target=lambda: asyncio.run(engine.try_decode(self.pcm)))
        thread.start()
        try:
            self.assertTrue(active.wait(2))
            self.assertEqual(self.compare(self.key).status_code, 503)
            self.runtime.provider.assert_not_awaited()
        finally:
            release.set()
            thread.join(3)

    def test_only_consistent_repeated_references_appear_as_suggestions(self):
        def suggestions():
            return self.client.get(self.path, headers=self.headers).json["suggestions"]
        self.assertFalse(suggestions())
        key = self.example("spegni studio.", "SPENDI studio!")
        self.assertEqual(suggestions(), [{"heard":"spendi studio","reference":"spegni studio","count":2}])
        other = self.example("accendi cucina")
        self.assertFalse(suggestions())
        self.debug.delete(other)
        self.debug.delete(key)
        self.assertFalse(suggestions())
        self.debug.stop()
        self.assertFalse(suggestions())

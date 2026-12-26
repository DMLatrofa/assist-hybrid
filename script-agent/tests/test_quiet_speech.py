"""Quiet local Italian speech, conservative corrections and confirmation boundaries."""
import unittest
from unittest.mock import AsyncMock

import numpy as np

from conversation import ConversationCoordinator
from fast_intents import LightFastPath
from italian_dictionary import disputed_heating_suggestion, suggest_heating, suggest_light
from italian_stt import Disagreement, _prepare_pcm
from models import Entity
from stt import AudioFormat, SttConfig, SttProfile, SttRuntime
from test_room_heating import heating
from test_studio_white import fixture


class QuietSpeechTests(unittest.TestCase):
    def test_quiet_input_shortens_only_the_ends_and_preserves_original(self):
        samples = np.zeros(160 * 330 + 37, dtype=np.float32)
        samples[160 * 90:160 * 130] = 0.007
        samples[160 * 205:160 * 230] = -0.003
        before = samples.copy()
        result = _prepare_pcm(samples)
        np.testing.assert_array_equal(result, before[160 * 50:160 * 270] * 8)
        np.testing.assert_array_equal(samples, before)
        self.assertEqual(result.dtype, np.float32)

    def test_keep_faint_separated_speech_at_either_edge(self):
        samples = np.zeros(160 * 310 + 60, dtype=np.float32)
        samples[160 * 125:160 * 175] = 0.02
        samples[160 * 15:160 * 25] = 0.00055
        samples[-160 * 15:] = -0.00051
        result = _prepare_pcm(samples)
        np.testing.assert_allclose(result, samples * 4, atol=1e-7)
        self.assertLessEqual(float(np.abs(result).max()), 0.080001)

    def test_leave_normal_loud_silent_stationary_noise_and_tiny_audio_alone(self):
        for level in (0, 0.0002, 0.25, -1):
            signal = np.zeros(16000, dtype=np.float32)
            signal[4000:10000] = level
            self.assertIs(_prepare_pcm(signal), signal)
        for signal in (np.full(16000, 0.005, dtype=np.float32),
                       np.zeros(0, dtype=np.float32), np.zeros(159, dtype=np.float32)):
            self.assertIs(_prepare_pcm(signal), signal)
        pulse = np.zeros(16000, dtype=np.float32)
        pulse[800:1440] = 0.005
        self.assertIs(_prepare_pcm(pulse), pulse)


class CorrectionTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.state = heating()
        self.engine = AsyncMock()
        self.provider = AsyncMock(side_effect=AssertionError("unexpected external transcription"))
        self.runtime = SttRuntime(
            SttConfig(SttProfile(kind="wyoming"), SttProfile(kind="api", protocol="deepseek")),
            provider=self.provider, accelerator=self.engine)
        self.state.stt_runtime = self.runtime
        self.agent = ConversationCoordinator(self.state)
        self.pair = Disagreement(("Spendite il musifone studio.", "Spendite il musicone studio."))

    async def say(self, value, turn, session):
        self.engine.try_decode.return_value = value
        text = await self.runtime.primary(turn, turn, b"AB" * 8000, AudioFormat(), "it", session,
                                          revision=self.state.configuration_revision)
        return await self.agent.handle(session, text, "it", turn_id=turn,
                                       audio_token=turn, dry_run=True)

    def tearDown(self):
        self.state.hass.call_service.assert_not_called()
        self.provider.assert_not_awaited()

    async def test_unambiguous_confirmation_only_in_same_conversation(self):
        for i, (value, action) in enumerate(((self.pair, "off"), ("Spegnite il musicone studio.", "off"),
                                             ("Accendite il musicone in Studio.", "on"))):
            session = str(i)
            first = await self.say(value, f"first{i}", session)
            self.assertFalse(first.calls)
            verb = "spegnere" if action == "off" else "accendere"
            self.assertEqual(first.text, f"Vuoi {verb} il riscaldamento in Studio?")
            foreign = await self.say("sì", f"other{i}", f"other{i}")
            self.assertFalse(foreign.calls)
            answer = await self.say("Sì.", f"yes{i}", session)
            self.assertEqual([c.variables for c in answer.calls], [{"action":action,"stanza":"studio"}])
            self.assertFalse((await self.say("Sì.", f"again{i}", session)).calls)

    async def test_uncertain_reply_and_cancellation_never_approve(self):
        for i, reply in enumerate(("no", "annulla", Disagreement(("sì", "no")))):
            first = await self.say(self.pair, f"a{i}", str(i))
            self.assertIsNotNone(first._suggestion)
            answer = await self.say(reply, f"b{i}", str(i))
            self.assertFalse(answer.calls)

    async def test_no_proposal_for_conflicting_or_unrelated_hypotheses(self):
        for other in ("Accendite il musicone studio", "Spegnite il musicone studio Hobby",
                      "Non spegnere il termosifone in studio", "Spegni la luce dello studio",
                      "Spendi studio", "Spegni la musica", "sì", "Spegni il riscaldamento"):
            pair = (self.pair.readings[0], other)
            self.assertIsNone(disputed_heating_suggestion(self.state, pair, "it", None), pair)
        self.assertIsNone(disputed_heating_suggestion(self.state, self.pair.readings, "en", None))
        for text in ("Spegnite il musicone", "Spegnite il musicone cucina", "spegni la musica studio",
                     "Accendi il musicone studio e spegni bagno", "Spegnite il musicone studio?",
                     "Non spegnite il musicone studio", "spendi 20 euro"):
            self.assertIsNone(suggest_heating(self.state, text, "it"), text)
        self.state.hass_info.catalog_entities["light.test"] = Entity("light.test", "Musicone")
        self.assertIsNone(suggest_heating(self.state, self.pair.readings[1], "it"))

    async def test_correction_is_revalidated_after_target_disappears(self):
        self.assertTrue((await self.say(self.pair, "a", "chat"))._suggestion)
        self.state.tools.clear()
        self.assertFalse((await self.say("sì", "b", "chat")).calls)

    async def test_short_locative_and_ambiguous_light_go_to_one_verified_lamp(self):
        state = fixture()
        coord = ConversationCoordinator(state)
        for i, (text, target) in enumerate((("Spegni in cucina.", "light.cucina_principale"),
                                             ("Spegni in studio", "light.esempio_studio"),
                                             ("Spegni in studio Hobby", "light.esempio_hobby"))):
            plan = await coord.handle(str(i), text, "it", dry_run=True)
            self.assertEqual(plan.targets, (target,))
            self.assertEqual(plan.calls[0].variables["action"], "off")
        plan = await coord.handle("unclear", "Spendi studio.", "it", dry_run=True)
        self.assertFalse(plan.calls)
        self.assertIn("spegnere la luce", plan.text)
        answer = await coord.handle("unclear", "sì", "it", dry_run=True)
        self.assertEqual(answer.targets, ("light.esempio_studio",))
        self.assertEqual(answer.calls[0].variables["action"], "off")
        state.hass.call_service.assert_not_called()

    def test_alias_collision_prevents_shortcuts(self):
        state = fixture()
        info = state.hass_info
        info.catalog_entities["light.other"] = Entity("light.other", "In cucina")
        info.catalog_entities["light.more"] = Entity("light.more", "Spendi")
        path = LightFastPath()
        self.assertIsNone(path.recognize(state, "Spegni in cucina", "it"))
        self.assertIsNone(suggest_light(state, path, "spendi studio", "it"))

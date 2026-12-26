"""Vosk may only annotate live local debug samples, never select an action."""
import asyncio
import os
import unittest
from pathlib import Path

from stt import AudioFormat, SttConfig, SttProfile, SttRuntime
from test_room_heating import heating
from test_room_lights import configure, setup_verified_lights, KITCHEN

PCM = b"\x40\x01" * 16000


class VocabularyTests(unittest.TestCase):
    @unittest.skipUnless(os.getenv("VOSK_TEST_DIR"), "requires local Italian Vosk files")
    def test_silent_admin_probe_does_not_activate_debug_or_call_ha(self):
        from vosk_shadow import Observer, Decoder
        from web_server import make_web_server
        from test_phase6_release_candidate import ADMIN_TOKEN, AUTH, FIXTURE
        state = setup_verified_lights()
        state.stt_runtime = SttRuntime(SttConfig(SttProfile("wyoming")),
                                       observer=Observer(Decoder(state, Path(os.environ["VOSK_TEST_DIR"]))))
        client = make_web_server(state, FIXTURE, admin_token=ADMIN_TOKEN).test_client()
        path = "/diagnostics/audio"
        request = {"action": "check-vosk"}
        self.assertEqual(client.post(path, json=request).status_code, 401)
        self.assertEqual(client.post(path, headers=AUTH, json=request).status_code, 403)
        page = client.get("/diagnostics", headers=AUTH)
        headers = dict(AUTH, **{"X-Admin-CSRF": page.headers["X-Admin-CSRF"]})
        response = client.post(path, headers=headers, json=request)
        self.assertEqual(response.status_code, 200)
        self.assertGreater(response.json["check"]["phrases"], 0)
        self.assertFalse(response.json["enabled"])
        self.assertEqual(response.json["items"], [])
        state.hass.call_service.assert_not_called()

    def test_only_available_shortcuts_and_device_names_follow_changes(self):
        from vosk_shadow import vocabulary
        state = setup_verified_lights()
        first = vocabulary(state)
        for label in ("studio", "studio blue", "cucina", "salone", "scrivania"):
            self.assertIn("spegni " + label, first)
        self.assertIn("accendi cucina", first)
        self.assertNotIn("spegni termosifone studio", first)
        self.assertFalse(any("sonoff" in cmd or "." in cmd for cmd in first))
        configure(state, "cucina", KITCHEN, ["zona pranzo"])
        second = vocabulary(state)
        self.assertIn("accendi zona pranzo", second)
        self.assertNotIn("accendi cucina", second)
        state.hass.call_service.assert_not_called()

    def test_room_heating_does_not_expand_to_unavailable_rooms(self):
        from vosk_shadow import vocabulary
        phrases = vocabulary(heating())
        self.assertIn("spegni termosifone studio", phrases)
        self.assertIn("accendi riscaldamento camera", phrases)
        self.assertNotIn("accendi termosifone cucina", phrases)
        self.assertNotIn("spegni studio", phrases)

    def test_coverage_rejects_lost_words_and_low_confidence(self):
        from vosk_worker import assess
        words = [dict(word="spegni", start=.0, end=.3, conf=1),
                 dict(word="studio", start=.3, end=.6, conf=1)]
        phrase = "spegni studio"
        def score(audio, choices=(phrase,)):
            return assess(audio, dict(text=phrase, result=words), choices)["status"]
        short = PCM[:19200] + bytes(12800)
        self.assertEqual(score(short), "candidate")
        # A constant tone throughout has no measurable noise floor.
        self.assertEqual(score(PCM[:27200] + bytes(4800)), "extra")
        self.assertEqual(score(short, ()), "outside")
        self.assertNotEqual(score(bytes(32000)), "candidate")
        words[0]["conf"] = .89
        self.assertEqual(score(short), "uncertain")

    def test_low_frequency_noise_is_not_lost_speech(self):
        import math
        import struct
        from vosk_worker import assess

        def tone(hz, amplitude=1200):
            return b"".join(struct.pack("<h", round(amplitude*math.sin(2*math.pi*hz*i/16000)))
                            for i in range(4800))

        text = "spegni studio"
        def score(edge, middle, conf=1.0, **kwargs):
            words = [dict(word="spegni", start=.5, end=.8, conf=conf),
                     dict(word="studio", start=.8, end=1.1, conf=conf)]
            audio = edge + bytes(6400) + middle + bytes(6400) + kwargs.get("tail", edge)
            return assess(audio, dict(text=text, result=words), [text])

        speech = tone(230) + tone(440)
        rumble = tone(30, 700)
        recovered = score(rumble, speech)
        self.assertEqual(recovered["status"], "candidate")
        self.assertGreater(recovered["extra_pct"], 15)
        self.assertLess(recovered["filtered_extra_pct"], 3)
        self.assertEqual(score(rumble, speech, .85)["status"], "uncertain")
        self.assertEqual(score(tone(150), speech, tail=rumble)["status"], "extra")
        self.assertEqual(score(rumble, speech, tail=tone(320))["status"], "extra")
        self.assertEqual(score(rumble, rumble*2)["status"], "extra")
        self.assertEqual(score(bytes(9600), speech)["status"], "candidate")

    def test_incomplete_model_is_never_loaded(self):
        from vosk_worker import verify
        with self.assertRaises((ValueError, OSError)):
            verify(Path(__file__).parent)


class ShadowTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        from vosk_shadow import Observer
        self.started, self.resume = asyncio.Event(), asyncio.Event()
        async def predict(audio):
            self.started.set()
            await self.resume.wait()
            return dict(text="spegni studio", status="candidate", ms=91)
        self.observer = Observer(predict)
        async def provider(*args):
            return "Accendi studio."
        self.runtime = SttRuntime(SttConfig(SttProfile("wyoming")), provider=provider,
                                  observer=self.observer)
        self.debug = self.runtime.audio_debug
        self.debug.start()
        self.addCleanup(self.debug.stop)

    async def feed(self, turn="turn", language="it", trial=False):
        return await self.runtime.primary(turn, "token", PCM, AudioFormat(), language, "session",
                                          debug_epoch=self.debug.epoch(), trial=trial)

    async def test_no_wait_no_override_no_normal_log_and_rescore(self):
        self.assertEqual(await asyncio.wait_for(self.feed(), 1), "Accendi studio.")
        await asyncio.wait_for(self.started.wait(), 1)
        self.assertFalse(self.runtime.vault.records)
        self.assertEqual(await self.feed("other", trial=True), "")
        self.assertEqual(self.debug.snapshot()["items"][0]["vosk"]["status"], "busy")
        self.resume.set()
        await self.observer.task
        sample = self.debug.snapshot()["items"][1]
        self.assertEqual(sample["vosk"]["text"], "spegni studio")
        self.assertEqual(sample["transcript"], "Accendi studio.")
        self.assertNotIn("studio", str(self.runtime.diagnostics))
        self.debug.annotate(sample["id"], "Spegni studio!")
        self.assertEqual(self.debug.snapshot()["vosk"]["exact"], 1)
        self.assertEqual(self.debug.snapshot()["vosk"]["primary_exact"], 0)
        self.debug.annotate(sample["id"], "Accendi studio")
        self.assertEqual(self.debug.snapshot()["vosk"]["exact"], 0)
        self.assertEqual(self.debug.snapshot()["vosk"]["primary_exact"], 1)

    async def test_stop_and_delete_discard_pending_results(self):
        await self.feed()
        await asyncio.wait_for(self.started.wait(), 1)
        self.debug.delete(self.debug.snapshot()["items"][0]["id"])
        self.debug.stop()
        self.debug.start()
        self.resume.set()
        await self.observer.task
        self.assertEqual(self.debug.snapshot()["items"], [])
        self.assertEqual(self.debug.snapshot()["vosk"]["reviewed"], 0)

    async def test_no_capture_outside_local_italian_debug(self):
        await self.feed(language="en")
        self.runtime.config = SttConfig(SttProfile("api"))
        await self.feed()
        self.runtime.config = SttConfig(SttProfile("wyoming"))
        self.debug.stop()
        await self.feed()
        await asyncio.sleep(0)
        self.assertFalse(self.started.is_set())

    async def test_error_is_local_and_non_fatal(self):
        async def fail(audio):
            raise RuntimeError("private")
        from vosk_shadow import Observer
        self.runtime.observer = Observer(fail)
        self.assertEqual(await self.feed(), "Accendi studio.")
        await self.runtime.observer.task
        self.assertEqual(self.debug.snapshot()["items"][0]["vosk"], {"status": "error"})
        self.assertNotIn("private", str(self.debug.snapshot()))

    async def test_submission_failure_does_not_replace_primary(self):
        def broken(*args):
            raise RuntimeError("no loop")
        self.observer.submit = broken
        self.assertEqual(await self.feed(), "Accendi studio.")
        self.assertEqual(self.debug.snapshot()["items"][0]["vosk"], {"status": "error"})

    @unittest.skipUnless(os.getenv("VOSK_TEST_DIR"), "requires local Italian Vosk files")
    async def test_isolated_worker_with_real_library(self):
        from vosk_shadow import Decoder
        runner = Decoder(setup_verified_lights(), Path(os.environ["VOSK_TEST_DIR"]))
        try:
            for _ in range(2):
                result = await runner(bytes(32000))
                self.assertEqual(result["status"], "empty")
        finally:
            await runner.close()

"""Language isolation and end-to-end decisions with synthetic, non-executing inputs."""
import asyncio
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, patch

import italian_stt as parakeet
from conversation import ConversationCoordinator
from stt import AudioFormat, SttConfig, SttProfile, SttRuntime
from test_room_heating import heating
from test_room_lights import setup_verified_lights, configure, KITCHEN
from vosk_shadow import Observer, vocabulary, select_command, CONFLICT

PCM = b'\x00\x01' * 16000
LOCAL = SttProfile("wyoming", "tcp://127.0.0.1:10300")
ON = "turn on the kitchen light"
OFF = "turn off the kitchen light"


class LanguageTests(unittest.TestCase):
    def test_prompts_are_language_specific_and_must_be_complete(self):
        prompts = ["Hello, assistant. Turn off the light.", "I speak English. Turn off the light."]
        self.assertEqual(parakeet.decode_views(prompts, language="en"), "Turn off the light.")
        self.assertIsNone(parakeet.decode_views(prompts, language="it"))
        self.assertIsNone(parakeet.decode_views(["Hello, assistantship.", prompts[1]], language="en"))
        self.assertIsInstance(parakeet.decode_views([prompts[0], "I speak English. Turn on the light."],
                                                   language="en"), parakeet.Disagreement)

    def test_single_model_for_both_and_upgrade_legacy_directory(self):
        with TemporaryDirectory() as tmp, patch("italian_stt._build_decoder") as build:
            data = Path(tmp)
            self.assertEqual(parakeet.model_dir(data), data / "parakeet")
            old = data / "parakeet-it"
            old.mkdir()
            (old / "enabled").touch()
            (old / "en.enabled").touch()
            engine = parakeet.load_italian_stt(parakeet.model_dir(data), LOCAL)
            build.assert_called_once_with(old, ["it", "en"])
            engine.close()

    def test_italian_near_miss_requires_exact_second_view(self):
        command = "spegni cucina"
        report = {"text":command, "status":"candidate", "confidence":1.0}
        self.assertEqual(select_command(report, "spenni cucina", [command]), CONFLICT)
        both = parakeet.Disagreement(("spenni cucina.", "Spegni cucina."))
        self.assertEqual(select_command(report, both, [command]), command)

    def test_veto_does_not_trim_negations_extra_instructions_or_other_rooms(self):
        report = {"text":OFF, "status":"candidate", "confidence":1.0}
        for phrase in [ON, "don't " + OFF, OFF + " in ten minutes", OFF + " and " + ON,
                       "turn off the bedroom light", "turn off the kitchen light?"]:
            self.assertEqual(select_command(report, phrase, [OFF, ON], language="en"), CONFLICT)


class PipelineTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.state = setup_verified_lights()
        configure(self.state, "cucina", KITCHEN, ["cucina", "kitchen"])
        self.free = AsyncMock(return_value=OFF + ".")
        self.vosk = AsyncMock(return_value=dict(status="candidate", confidence=1.0, text=OFF))
        self.vosk.commands = vocabulary(self.state, "en")
        self.fallback = AsyncMock(return_value="Wyoming")
        self.runtime = SttRuntime(SttConfig(LOCAL), provider=self.fallback, accelerator=SimpleNamespace(
            languages={"it","en"}, try_decode=self.free))
        self.runtime.observers["en"] = Observer(self.vosk)
        self.runtime.active_languages.add("en")
        self.state.stt_runtime = self.runtime
        self.agent = ConversationCoordinator(self.state)

    async def hear(self, lang, turn="t", **kwargs):
        return await self.runtime.primary(turn, turn, PCM, AudioFormat(), lang, "house",
                                          revision=self.state.configuration_revision, **kwargs)

    async def test_bound_vosk_result_reaches_only_the_verified_light(self):
        self.assertIn(OFF, self.vosk.commands)
        self.assertNotIn(OFF, vocabulary(self.state, "it"))
        text = await self.hear("en_US")
        self.free.assert_awaited_once_with(PCM, profile="paired", language="en")
        plan = await self.agent.handle("house", text, "en-US", turn_id="t", audio_token="t", dry_run=True)
        self.assertEqual(plan.source, "vosk")
        self.assertEqual([c.variables for c in plan.calls], [{"target":KITCHEN, "action":"off"}])
        self.fallback.assert_not_awaited()

    async def test_cross_language_or_disputed_audio_never_dispatches(self):
        for turn, lang in [("a","it"), ("b","en")]:
            if lang == "en":
                self.free.return_value = ON
            text = await self.hear("en", turn)
            plan = await self.agent.handle("house", text, lang, turn_id=turn, audio_token=turn, dry_run=True)
            self.assertEqual(plan.kind, "clarify")
            self.assertFalse(plan.calls)

    async def test_language_routing_and_original_audio_for_wyoming(self):
        self.free.return_value = None
        for num, lang in enumerate(["en", "it-IT", "fr"]):
            self.assertEqual(await self.hear(lang, str(num)), "Wyoming")
            self.assertEqual(self.fallback.await_args.args, (LOCAL, PCM, AudioFormat(), lang))
        self.assertEqual(self.free.await_count, 2)
        self.vosk.assert_awaited_once()

    async def test_trial_returns_no_command_and_tracks_english_debug_language(self):
        debug = self.runtime.audio_debug
        debug.start()
        self.addCleanup(debug.stop)
        self.assertEqual(await self.hear("en", trial=True, debug_epoch=debug.epoch()), "")
        await self.runtime.observers["en"].task
        self.assertEqual(debug.snapshot()["items"][0]["language"], "en")
        self.assertFalse(self.runtime.vault.records)
        self.fallback.assert_not_awaited()

    async def test_heating_has_its_own_validated_route(self):
        state = heating()
        phrase = "turn off the heating in the studio"
        self.assertIn(phrase, vocabulary(state, "en"))
        result = await ConversationCoordinator(state).handle("s", phrase, "en", dry_run=True)
        self.assertEqual(result.calls[0].variables, {"stanza":"studio", "action":"off"})
        state.hass.call_service.assert_not_awaited()

    async def test_wyoming_transport_receives_selected_language(self):
        from wyoming.event import async_read_event, async_write_event
        from wyoming.asr import Transcribe, Transcript
        from wyoming.audio import AudioStop
        languages = []
        async def service(reader, writer):
            languages.append(Transcribe.from_event(await async_read_event(reader)).language)
            while event := await async_read_event(reader):
                if AudioStop.is_type(event.type):
                    break
            await async_write_event(Transcript(text="ok").event(), writer)
            writer.close()
            await writer.wait_closed()
        async with await asyncio.start_server(service, "127.0.0.1", 0) as server:
            endpoint = "tcp://127.0.0.1:" + str(server.sockets[0].getsockname()[1])
            runtime = SttRuntime(SttConfig(SttProfile("wyoming", endpoint)))
            for lang in ("it-IT", "en_US"):
                self.assertEqual(await runtime.primary(lang,lang,PCM,AudioFormat(),lang,"test"), "ok")
        self.assertEqual(languages, ["it", "en"])

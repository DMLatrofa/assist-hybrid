"""Both recordings belong to one unanswered direct-control question."""
import asyncio
import tempfile
import unittest
from unittest.mock import AsyncMock, Mock

from conversation import ConversationCoordinator
from stt import AudioFormat, SttConfig, SttProfile, SttRuntime, SttUnavailable
from test_ask_before_stt import disagree
from test_automatic_home import example
from test_home_profile import fixture


OPENAI = SttProfile(kind="api", endpoint="https://api.openai.com/v1", model="gpt-4o-transcribe")
DEEPSEEK = SttProfile(kind="api", protocol="deepseek")


class ProfileAudioTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = tmp.name

    def setup_home(self, replies, primary=OPENAI, fallback=DEEPSEEK, *, manual=False, accelerator=None):
        self.state = fixture()[0] if manual else example(self.root)
        self.provider = AsyncMock(side_effect=replies)
        self.runtime = self.state.stt_runtime = SttRuntime(
            SttConfig(primary, fallback), provider=self.provider, accelerator=accelerator)
        self.agent = ConversationCoordinator(self.state)
        self.call = self.state.hass.call_service

    async def say(self, key, lang="it", session="one", origin="desk", preview=False):
        text = await self.runtime.primary(key, key, key.encode() * 16000, AudioFormat(), lang, session,
                                          revision=self.state.configuration_revision)
        return await self.agent.handle(session, text, lang, turn_id=key, audio_token=key,
                                       dry_run=preview, origin=(origin,))

    async def test_one_missing_room_pair_uses_both_recordings_in_order(self):
        for lang, first, answer, exact, target in [
            ("it", "Spegni la luce", "Lo studo", "Lo studio", "light.desk"),
            ("en", "Turn off the light", "Ofice", "Office", "light.desk"),
            ("it", "Accendi il termosifone", "Studo", "Studio", "climate.red"),
            ("en", "Turn on the radiator", "Ofice", "The office", "climate.red"),
        ]:
            for a, b in [(OPENAI, DEEPSEEK), (DEEPSEEK, OPENAI)]:
                for manual in (False, True):
                    with self.subTest(lang=lang, primary=a.protocol, manual=manual, target=target):
                        self.setup_home([first, answer, first, exact], a, b, manual=manual)
                        self.assertEqual((await self.say("a", lang)).kind, "clarify")
                        self.assertEqual(self.provider.await_count, 1)
                        self.assertEqual(self.runtime.vault.size, 16000)
                        result = await self.say("b", lang)
                        self.assertEqual((result.kind, result.targets), ("action", (target,)))
                        self.call.assert_awaited_once()
                        self.assertEqual(self.runtime.vault.size, 0)
                        self.assertEqual([(c.args[0], c.args[1][:1]) for c in self.provider.await_args_list],
                                         [(a, b"a"), (a, b"b"), (b, b"a"), (b, b"b")])
                        self.assertIs(await self.agent.handle("one", answer, lang, turn_id="b",
                                                               origin=("desk",)), result)
                        self.call.assert_awaited_once()

    async def test_local_answer_cancel_negation_unrelated_and_new_command(self):
        for answer, calls in (("Lo studio", 1), ("Annulla", 0), ("non spegnere lo studio", 0),
                              ("spegni termosifone studo", 0), ("Accendi corridoio", 1),
                              ("studio e corridoio", 0), ("la lista della spesa", 0)):
            with self.subTest(answer=answer):
                self.setup_home(["Spegni la luce", answer])
                await self.say("a")
                await self.say("b")
                self.assertEqual(self.provider.await_count, 2)
                self.assertEqual(self.call.await_count, calls)
                self.assertEqual(self.runtime.vault.size, 0)

    async def test_no_upload_without_both_matching_turns(self):
        for key in ("lang", "session", "origin", "preview", "revision", "expired", "missing"):
            with self.subTest(key=key):
                self.setup_home(["Spegni la luce", "Lo studo"])
                await self.say("a")
                kwargs = {}
                if key == "revision":
                    self.state.configuration_revision += 1
                elif key == "expired":
                    now = self.agent.store.clock()
                    self.agent.store.clock = lambda: now + 61
                elif key == "missing":
                    self.runtime.vault.discard("one", "a")
                else:
                    kwargs[key] = {"lang": "en", "session": "two", "origin": "hall", "preview": True}[key]
                await self.say("b", **kwargs)
                self.assertEqual(self.provider.await_count, 2)
                self.call.assert_not_awaited()

    async def test_changed_verb_room_domain_qualifiers_or_partial_result(self):
        for corrected in (["Accendi la luce", "studio"], ["Spegni la luce", "corridoio"],
                          ["Spegni la luce", "tutto"], ["Spegni la luce", "lo studo"],
                          ["Spegni il termosifone", "studio"], ["Spegni la luce", "non studio"],
                          ["Spegni la luce", "studio e accendi corridoio"],
                          ["Spegni la luce", SttUnavailable()]):
            with self.subTest(corrected=corrected):
                self.setup_home(["Spegni la luce", "Lo studo", *corrected])
                await self.say("a")
                self.assertEqual((await self.say("b")).kind, "clarify")
                self.call.assert_not_awaited()
                self.assertEqual(self.runtime.vault.size, 0)

    async def test_parakeet_disagreement_and_outage(self):
        for answer, expected in (("studio", "action"), ("corridoio", "clarify"),
                                 (SttUnavailable(), "action")):
            with self.subTest(answer=answer):
                engine = Mock(languages=("it", "en"), try_decode=AsyncMock(side_effect=[disagree(), disagree()]))
                cloud = (["accendi studio", answer] if isinstance(answer, str)
                         else [answer, "accendi studio", "studio"])
                self.setup_home(cloud, SttProfile(kind="wyoming"), OPENAI, accelerator=engine)
                self.assertEqual((await self.say("a")).kind, "clarify")
                self.provider.assert_not_awaited()
                plan = await self.say("b")
                self.assertEqual(plan.kind, expected)
                self.assertEqual(self.call.await_count, int(expected == "action"))
                self.assertEqual(self.runtime.vault.size, 0)

    async def test_inflight_reconfiguration_or_cancellation_drops_audio(self):
        for cancel in (False, True):
            with self.subTest(cancel=cancel):
                self.setup_home(["Spegni la luce", "Lo studo"])
                await self.say("a")
                async def changed(*args):
                    if cancel:
                        raise asyncio.CancelledError
                    self.state.configuration_revision += 1
                    return ["Spegni la luce", "studio"], [1, 2]
                self.runtime.correct = changed
                if cancel:
                    with self.assertRaises(asyncio.CancelledError):
                        await self.say("b")
                else:
                    self.assertEqual((await self.say("b")).kind, "clarify")
                self.call.assert_not_awaited()
                self.assertEqual(self.runtime.vault.size, 0)

    async def test_preview_remains_a_preview_and_no_fallback_means_no_audio(self):
        self.setup_home(["Spegni la luce", "Studo", "spegni la luce", "studio"])
        await self.say("a", preview=True)
        self.assertEqual((await self.say("b", preview=True)).targets, ("light.desk",))
        self.call.assert_not_awaited()
        self.setup_home(["Spegni la luce", "Studo"], fallback=None)
        await self.say("a")
        await self.say("b")
        self.assertEqual(self.runtime.vault.size, 0)
        self.assertEqual(self.provider.await_count, 2)
        self.call.assert_not_awaited()

    async def test_no_inherited_target_or_unnecessary_preview_upload(self):
        for first, second, action in (("Spegni studo", "Spegni la luce", False),
                                      ("Spegni la luce", "Lo studio", True)):
            self.setup_home([first, second])
            await self.say("a", preview=True)
            result = await self.say("b", preview=True)
            self.assertEqual(self.provider.await_count, 2)
            self.assertEqual(result.kind, "action" if action else "clarify")
            self.assertEqual(self.runtime.vault.size, 0)
            self.call.assert_not_awaited()

    async def test_unstamped_recording_is_not_carried_into_new_profile(self):
        self.setup_home(["Spegni la luce", "Studo"])
        first = await self.runtime.primary("a", "a", b"ab" * 8000, AudioFormat(), "it", "one")
        self.state.configuration_revision += 1
        await self.agent.handle("one", first, "it", turn_id="a", audio_token="a", origin=("desk",))
        self.assertEqual(self.runtime.vault.size, 0)
        await self.say("b")
        self.assertEqual(self.provider.await_count, 2)
        self.call.assert_not_awaited()

    async def test_stream_cannot_switch_provider_or_revision_while_listening(self):
        from intent_server import ScriptAgentEventHandler
        from wyoming.asr import Transcribe
        from wyoming.audio import AudioStart, AudioChunk, AudioStop
        for change in ("runtime", "revision"):
            self.setup_home(["Spegni la luce"])
            handler = object.__new__(ScriptAgentEventHandler)
            handler.state = self.state
            handler._speech, handler._audio = None, bytearray()
            handler.write_event = AsyncMock()
            context = dict(script_agent_audio=1, conversation_id="one", turn_id="a", audio_token="a")
            for event in (Transcribe(language="it", context=context).event(),
                          AudioStart(16000, 2, 1).event(),
                          AudioChunk(16000, 2, 1, b"ab" * 8000).event()):
                self.assertTrue(await handler._handle_event(event))
            if change == "runtime":
                self.state.stt_runtime = SttRuntime(SttConfig(DEEPSEEK, OPENAI), provider=self.provider)
            else:
                self.state.configuration_revision += 1
            self.assertFalse(await handler._handle_event(AudioStop().event()))
            self.assertEqual(handler.write_event.await_args.args[0].type, "error")
            self.provider.assert_not_awaited()
            self.assertFalse(handler._audio)

    async def test_unavailable_target_is_not_a_speech_failure(self):
        for first, answer in (("Spegni la luce", "Studio"), ("Spegni studio", "Studo")):
            self.setup_home([first, answer])
            self.state.hass_info.states["light.desk"].state = "unavailable"
            await self.say("a")
            await self.say("b")
            self.assertEqual(self.provider.await_count, 2)
            self.call.assert_not_awaited()
            self.assertEqual(self.runtime.vault.size, 0)

    async def test_wyoming_streams_stamp_both_turns_before_direct_correction(self):
        from intent_server import ScriptAgentEventHandler
        from wyoming.asr import Transcribe, Transcript
        from wyoming.audio import AudioStart, AudioChunk, AudioStop
        self.setup_home(["Turn off the light", "Ofice", "Turn off the light", "Office"])
        for key in ("a", "b"):
            handler = object.__new__(ScriptAgentEventHandler)
            handler.state = self.state
            handler._speech, handler._audio = None, bytearray()
            handler.write_event = AsyncMock()
            context = dict(script_agent_audio=1, conversation_id="one", turn_id=key, audio_token=key)
            for event in (Transcribe(language="en", context=context).event(),
                          AudioStart(16000, 2, 1).event(),
                          AudioChunk(16000, 2, 1, key.encode() * 16000).event(), AudioStop().event()):
                self.assertTrue(await handler._handle_event(event))
            transcript = Transcript.from_event(handler.write_event.await_args.args[0])
            self.assertEqual(self.runtime.vault.records[key].revision, self.state.configuration_revision)
            result = await self.agent.handle("one", transcript.text, "en", turn_id=key,
                                             audio_token=key, origin=("desk",))
            if key == "a":
                self.assertEqual(result.kind, "clarify")
                self.assertEqual(self.provider.await_count, 1)
        self.assertEqual(self.provider.await_count, 4)
        self.assertEqual((result.kind, result.targets), ("action", ("light.desk",)))
        self.call.assert_awaited_once()
        self.assertEqual(self.runtime.vault.size, 0)

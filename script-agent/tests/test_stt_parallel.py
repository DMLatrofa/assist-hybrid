import asyncio
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from stt import AudioFormat, SttConfig, SttError, SttProfile, SttRuntime


class ParallelFallbackTests(unittest.IsolatedAsyncioTestCase):
    async def before_timeout(self, awaitable):
        try:
            return await asyncio.wait_for(awaitable, 1)
        except TimeoutError:
            self.fail("The two fallback requests did not overlap")

    def runtime(self, provider, kind="api", *, first_session="session", second_session="session"):
        runtime = SttRuntime(
            SttConfig(SttProfile(kind="wyoming"), SttProfile(kind=kind)),
            provider=provider,
        )
        for turn, audio, session in (
            ("first", b"abcd", first_session),
            ("second", b"efgh", second_session),
        ):
            token = "token-" + turn
            runtime.vault.put(turn, token, audio, AudioFormat(), session)
            if session:
                self.assertTrue(runtime.vault.bind(session, turn, token))
        return runtime

    async def test_api_overlaps_requests_and_returns_text_and_timings_in_turn_order(self):
        second_finished = asyncio.Event()
        completed = []
        clock = 0.0

        async def provider(profile, audio, fmt, language):
            nonlocal clock
            if audio == b"abcd":
                await second_finished.wait()
                clock = 0.070
                completed.append("first")
                return "accendi"
            clock = 0.020
            completed.append("second")
            second_finished.set()
            return "studio"

        runtime = self.runtime(provider)
        with patch("stt.time", SimpleNamespace(monotonic=lambda: clock)):
            result = await self.before_timeout(runtime.correct("session", ["first", "second"], "it"))
        self.assertEqual(completed, ["second", "first"])
        self.assertEqual(result, (["accendi", "studio"], [70, 20]))

    async def test_validation_precedes_both_api_requests(self):
        sent = []

        async def provider(profile, audio, fmt, language):
            sent.append(audio)
            return "testo"

        for session, turns, second_session in (
            ("session", ["first", "first"], "session"),
            ("session", ["first", "missing"], "session"),
            ("session", ["first", "second"], "other"),
            ("session", ["first", "second"], None),
            (None, ["first", "second"], None),
        ):
            with self.subTest(session=session, turns=turns, second_session=second_session):
                sent.clear()
                runtime = self.runtime(provider, first_session=session, second_session=second_session)
                with self.assertRaises(SttError):
                    await runtime.correct(session, turns, "it")
                self.assertEqual(sent, [])

    async def test_failure_cancels_and_joins_the_other_api_request(self):
        started = asyncio.Event()
        stopped = asyncio.Event()
        sent = []

        async def provider(profile, audio, fmt, language):
            sent.append(audio)
            if audio == b"efgh":
                await started.wait()
                raise SttError("STT unavailable")
            started.set()
            try:
                await asyncio.Future()
            finally:
                await asyncio.sleep(0)
                stopped.set()

        runtime = self.runtime(provider)
        with self.assertRaisesRegex(SttError, "STT unavailable"):
            await self.before_timeout(runtime.correct("session", ["first", "second"], "it"))
        self.assertTrue(stopped.is_set())
        self.assertCountEqual(sent, [b"abcd", b"efgh"])

    async def test_cancellation_joins_both_api_requests(self):
        both_started = asyncio.Event()
        started = set()
        stopped = set()

        async def provider(profile, audio, fmt, language):
            started.add(audio)
            if len(started) == 2:
                both_started.set()
            try:
                await asyncio.Future()
            finally:
                if audio == b"efgh":
                    await asyncio.sleep(0)
                    await asyncio.sleep(0)
                stopped.add(audio)

        runtime = self.runtime(provider)
        correction = asyncio.create_task(runtime.correct("session", ["first", "second"], "it"))
        try:
            await self.before_timeout(both_started.wait())
        finally:
            correction.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await correction
        self.assertEqual(stopped, {b"abcd", b"efgh"})

    async def test_wyoming_runs_one_request_at_a_time(self):
        second_started = asyncio.Event()
        completed = []

        async def provider(profile, audio, fmt, language):
            if audio == b"abcd":
                with self.assertRaises(TimeoutError):
                    await asyncio.wait_for(second_started.wait(), 0.02)
                completed.append("first")
                return "accendi"
            second_started.set()
            completed.append("second")
            return "studio"

        runtime = self.runtime(provider, kind="wyoming")
        corrected, _ = await runtime.correct("session", ["first", "second"], "it")
        self.assertEqual(completed, ["first", "second"])
        self.assertEqual(corrected, ["accendi", "studio"])

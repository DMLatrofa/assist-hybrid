"""The Italian clock uses the time at home, never a generated answer."""
import unittest
from datetime import datetime
from unittest.mock import AsyncMock, Mock

from aiohttp import web
from aiohttp.test_utils import TestServer

from conversation import ConversationCoordinator, _safe_reading
from hass_api import HomeAssistant, HomeAssistantError
from home_extras import HomeExtra, recognize_home_extra
from test_conversation import fixture


class ClockTurns(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.state = fixture()
        self.addCleanup(self.state.llama_executor.shutdown)
        self.state.hass.get_local_time = AsyncMock()
        self.state.recognizer.get_tool_calls = Mock(side_effect=AssertionError("model called"))
        self.state.chat_router = Mock()
        self.agent = ConversationCoordinator(self.state)

    def tearDown(self):
        self.state.hass.call_service.assert_not_awaited()
        self.state.recognizer.get_tool_calls.assert_not_called()
        self.state.chat_router.chat.assert_not_called()

    def test_only_standalone_clock_questions(self):
        for text in ("Che ore sono?", "Che ora è?", "Che ora e.", "Adesso che ore sono?",
                     "Mi dici che ore sono adesso?", "Dimmi l’ora", "Puoi dirmi l'ora esatta?",
                     "Qual è l'ora attuale?", "Per favore, che ore sono?", "Che ore sono, per favore?",
                     "Sai che ore sono?", "Che ore sono in questo momento?",
                     "Qual è l'orario attuale?", "Che ora e'?", "Che ore sono a casa?"):
            self.assertEqual(recognize_home_extra(text, "it-IT"), HomeExtra("clock", ""), text)
            self.assertFalse(_safe_reading(self.state, text, "it"))
        for text in ("Che ore sono a New York?", "Tra che ore sono aperti?",
                     "A che ora è la riunione?", "Che ora è e accendi il salone",
                     "Non dirmi l'ora", "Dimmi l'ora di accensione", "Che ora sarà fra due ore?"):
            self.assertIsNone(recognize_home_extra(text, "it"), text)
        self.assertIsNone(recognize_home_extra("Che ore sono?", "fr"))

    async def test_fresh_home_time_across_turns_and_dst_changes(self):
        cases = [
            ("2026-03-29T01:59:58+01:00", "È l’una e 59 minuti."),
            ("2026-03-29T03:00:01+02:00", "Sono le 3."),
            ("2026-06-10T00:01:00+02:00", "È mezzanotte e un minuto."),
            ("2026-12-26T14:05:21+01:00", "Sono le 14 e 5 minuti."),
        ]
        self.state.hass.get_local_time.side_effect = [datetime.fromisoformat(t) for t, _ in cases]
        for i, (_, expected) in enumerate(cases):
            res = await self.agent.handle("chat", "Che ore sono?", "it", turn_id=str(i))
            self.assertEqual((res.kind, res.text, res.calls, res.targets), ("reply", expected, [], ()))
        self.assertEqual(self.state.hass.get_local_time.await_count, len(cases))

    async def test_italian_date_and_weekday_variants_use_the_clock_only(self):
        self.state.hass.get_local_time.return_value = datetime.fromisoformat("2026-12-26T14:05:21+01:00")
        for expected, phrases in (
            ("Oggi è sabato 26 dicembre 2026.", (
                "Che giorno è oggi?", "Oggi che giorno è?", "Che giorno siamo?",
                "Qual è il giorno di oggi?", "Qual è la data?", "A che giorno siamo?",
                "che giorno e oggi", "Che giorno oggi?", "Che data oggi?",
                "Che data è?", "Che data abbiamo oggi?",
                "Qual è la data di oggi?", "Mi dici la data odierna?", "Dimmi la data.",
                "Per favore, dimmi che giorno è oggi.", "Quanti ne abbiamo oggi?",
                "Dimmi la data e il giorno della settimana.",
            )),
            ("Oggi è sabato.", (
                "Che giorno della settimana è oggi?", "Che giorno della settimana è?",
                "Che giorno della settimana oggi?",
                "Oggi è che giorno della settimana?", "Che giorno della settimana siamo?",
                "Qual è il giorno della settimana?", "DIMMI IL GIORNO DELLA SETTIMANA!",
                "Che giorno è della settimana?", "In che giorno della settimana siamo?",
                "Oggi, che giorno della settimana è?", "Che giorno è oggi della settimana?",
                "Puoi dirmi che giorno della settimana è oggi?",
            )),
            ("Oggi è sabato 26 dicembre 2026. Sono le 14 e 5 minuti.", (
                "Che giorno è oggi e che ore sono?", "Dimmi data e ora.",
                "Che giorno oggi e che ore sono?", "Che ore sono a che giorno è?",
                "Dimmi la data e l’ora.",
                "Che ore sono e che giorno è?", "Qual è la data e l’ora?",
            )),
        ):
            for text in phrases:
                with self.subTest(text=text):
                    self.assertFalse(_safe_reading(self.state, text, "it"))
                    self.state.hass.get_local_time.reset_mock()
                    result = await self.agent.handle("chat", text, "it-IT")
                    self.assertEqual((result.kind, result.text), ("reply", expected))
                    self.assertFalse(result.issues or result.targets or result.calls)
                    self.state.hass.get_local_time.assert_awaited_once_with()

    async def test_home_midnight_year_change_and_leap_day(self):
        for stamp, expected in (
            ("2026-12-31T23:59:59+01:00", "Oggi è giovedì 31 dicembre 2026."),
            ("2027-01-01T00:00:00+01:00", "Oggi è venerdì primo gennaio 2027."),
            ("2028-02-29T00:01:00+01:00", "Oggi è martedì 29 febbraio 2028."),
            ("2026-07-06T00:05:00+02:00", "Oggi è lunedì 6 luglio 2026."),
        ):
            self.state.hass.get_local_time.return_value = datetime.fromisoformat(stamp)
            result = await self.agent.handle("same", "Che giorno è?", "it", turn_id=stamp)
            self.assertEqual(result.text, expected)

    def test_calendar_does_not_consume_other_dates_locations_or_commands(self):
        for text in ("Che giorno è domani?", "Che giorno era ieri?", "Che giorno è il 25 aprile?",
                     "Che giorno è oggi a New York?", "Che giorno è oggi e accendi il salone",
                     "Qual è la data della prossima riunione?", "Che giorno è Natale quest’anno?",
                     "Dimmi la data di scadenza", "Spegni la luce e dimmi la data",
                     "Non dirmi il giorno della settimana", "Che giorno è tra due settimane?"):
            self.assertIsNone(recognize_home_extra(text, "it"), text)
        self.assertIsNone(recognize_home_extra("Che giorno è?", "en"))

    async def test_calendar_preview_and_unavailable_clock(self):
        self.state.hass.get_local_time.return_value = datetime.fromisoformat("2026-12-26T03:00+01:00")
        plan = await self.agent.plan("tester", "Che giorno della settimana è?", "it")
        self.assertEqual(plan.text, "Oggi è sabato.")
        self.state.hass.get_local_time.side_effect = HomeAssistantError("denied")
        result = await self.agent.handle("chat", "Che data è oggi?", "it")
        self.assertEqual(result.issues, ["clock-unavailable"])
        self.assertIn("data", result.text)
        self.assertNotRegex(result.text, r"\d")
        self.assertFalse(result.calls)

    async def test_no_guess_on_failure_and_no_pending_action(self):
        self.state.hass.get_local_time.side_effect = TimeoutError()
        res = await self.agent.handle("chat", "Che ora è?", "it")
        self.assertEqual(res.issues, ["clock-unavailable"])
        self.assertNotRegex(res.text, r"\d")
        self.assertFalse(res.calls)
        self.assertIsNone(self.agent._session("chat").pending)

    async def test_tester_only_reads_the_clock(self):
        self.state.hass.get_local_time.return_value = datetime.fromisoformat("2026-01-05T12:00+01:00")
        for plan in (await self.agent.plan("tester", "Che ore sono?", "it"),
                     await self.agent.handle("tester", "Che ora è?", "it", dry_run=True)):
            self.assertEqual(plan.text, "È mezzogiorno.")
            self.assertFalse(plan.calls or plan.targets)


class ClockApi(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.requests = []
        self.status = 200
        self.output = "2026-12-26T03:17:03.123456+01:00"

        async def handler(request):
            self.requests.append((request.headers.get("Authorization"), await request.json()))
            return web.Response(text=self.output, status=self.status)

        app = web.Application()
        app.router.add_post("/core/api/template", handler)
        server = TestServer(app, host="127.0.0.1")
        await server.start_server()
        self.addAsyncCleanup(server.close)
        self.client = HomeAssistant("test", str(server.make_url("/core/api/")))

    async def test_template_is_fixed_and_keeps_home_offset(self):
        actual = await self.client.get_local_time()
        self.assertEqual(actual.isoformat(), self.output)
        self.assertEqual(self.requests, [("Bearer test", {"template": "{{ now().isoformat() }}"})])

    async def test_invalid_or_naive_time_and_denied_access(self):
        for response, code in (("bad", 200), ("2026-12-26T03:17", 200),
                               ("2026-12-26T03:17+01:00", 403)):
            self.output, self.status = response, code
            with self.assertRaises(HomeAssistantError):
                await self.client.get_local_time()

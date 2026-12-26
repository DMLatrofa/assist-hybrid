"""Pipeline diagnostics expose timings, never the input, URL, or household."""
import json
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

from wyoming.asr import Transcript
from wyoming.handle import Handled
from conversation import Plan
from intent_server import ScriptAgentEventHandler
from pipeline_metrics import pipeline_metrics, stage_times
from turn_context import DISPATCH_MESSAGES


def events():
    return [dict(type=kind, timestamp=f"2026-12-25T18:00:{second:02d}.{ms:03d}+01:00",
                 data={"text": "PRIVATE", "url": "PRIVATE"})
            for kind, second, ms in (("stt-start", 0, 0), ("stt-vad-end", 2, 0),
                                     ("stt-end", 2, 500), ("intent-start", 2, 550),
                                     ("intent-end", 2, 600), ("tts-start", 2, 620), ("tts-end", 2, 950))]


class MetricsTests(unittest.IsolatedAsyncioTestCase):
    def test_times_do_not_mix_capture_or_missing_events(self):
        self.assertEqual(stage_times(events()), dict(stt_ms=500, intent_ms=50, tts_ms=330,
                                                     vad_to_tts_end_ms=950))
        partial = [x for x in events() if x["type"] not in ("stt-vad-end", "tts-end")]
        self.assertEqual(stage_times(partial), {"intent_ms": 50})
        self.assertEqual(stage_times([]), {})
        self.assertEqual(stage_times(list(reversed(events()))), {})

    async def test_only_matching_pipeline_and_no_export_of_payload(self):
        pipe = dict(id="PRIVATE", name="Script Agent Hybrid",
                    conversation_engine="conversation.script_agent_bridge")
        ws = AsyncMock(side_effect=[{"pipelines": [pipe], "preferred_pipeline": "other"},
                                    {"pipeline_runs": [{"pipeline_run_id": "PRIVATE"}]},
                                    {"events": events()}])
        result = await pipeline_metrics(SimpleNamespace(_registry_command=ws))
        self.assertNotIn("PRIVATE", json.dumps(result))
        self.assertEqual(result["runs"][0]["stt_ms"], 500)
        self.assertFalse(result["preferred"])
        for pipes in ([], [pipe, pipe], [dict(pipe, name="other")]):
            ws = AsyncMock(return_value={"pipelines": pipes})
            with self.assertRaises(ValueError):
                await pipeline_metrics(SimpleNamespace(_registry_command=ws))
            self.assertEqual(ws.await_count, 1)

    async def test_known_failures_communicated_without_leaking_provider_messages(self):
        for issue in ("chat-unavailable", "service-error", "target-unavailable"):
            handler = object.__new__(ScriptAgentEventHandler)
            handler.state = SimpleNamespace(model_rebuilding=Mock(is_set=lambda: False),
                                            recognizer=SimpleNamespace(ready=True))
            handler.write_event = AsyncMock()
            coordinator = SimpleNamespace(handle=AsyncMock(return_value=Plan(
                "error", "PRIVATE", issues=[issue])))
            with patch("intent_server.live_coordinator", return_value=coordinator):
                await handler._handle_event(Transcript(text="x", language="it",
                                            context={"conversation_id": "s"}).event())
            event = handler.write_event.await_args.args[0]
            self.assertTrue(Handled.is_type(event.type))
            answer = Handled.from_event(event)
            self.assertFalse(answer.continue_conversation)
            self.assertNotIn("PRIVATE", answer.text)
            self.assertIn(DISPATCH_MESSAGES.get(issue, "conversazionale"), answer.text)

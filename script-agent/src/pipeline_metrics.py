"""On-demand HA stage durations for Hybrid. Never forward HA debug payloads."""
import asyncio
from datetime import datetime

_STAGES = (
    ("stt_ms", "stt-vad-end", "stt-end"),
    ("intent_ms", "intent-start", "intent-end"),
    ("tts_ms", "tts-start", "tts-end"),
    ("vad_to_tts_end_ms", "stt-vad-end", "tts-end"),
)
_EVENTS = {kind for _, start, end in _STAGES for kind in (start, end)}


def stage_times(events):
    times = {}
    for event in events:
        try:
            kind = event["type"]
            if kind not in _EVENTS:
                continue
            stamp = datetime.fromisoformat(event["timestamp"])
            if stamp.tzinfo is None or kind in times:
                return {}
            times[kind] = stamp
        except (KeyError, ValueError, TypeError):
            return {}
    result = {}
    for key, start, end in _STAGES:
        if start not in times or end not in times:
            continue
        elapsed = (times[end] - times[start]).total_seconds()
        if elapsed >= 0 and list(times).index(start) < list(times).index(end):
            result[key] = round(elapsed * 1000)
    return result


async def pipeline_metrics(hass):
    """Read only the named bridge, one run at a time. Return bounded metadata."""
    async with asyncio.timeout(8):
        ws = hass._registry_command
        catalog = await ws({"type": "assist_pipeline/pipeline/list"})
        ids = [p["id"] for p in catalog["pipelines"]
               if p.get("name") == "Script Agent Hybrid"
               and p.get("conversation_engine") == "conversation.script_agent_bridge"]
        if len(ids) != 1:
            raise ValueError("No unique Hybrid pipeline")
        pid = ids[0]
        listing = await ws({"type": "assist_pipeline/pipeline_debug/list", "pipeline_id": pid})
        runs = []
        for run in reversed(listing["pipeline_runs"][-10:]):
            details = await ws({"type": "assist_pipeline/pipeline_debug/get", "pipeline_id": pid,
                                "pipeline_run_id": run["pipeline_run_id"]})
            durations = stage_times(details["events"])
            if durations:
                runs.append(durations)
        return {"preferred": pid == catalog.get("preferred_pipeline"), "runs": runs}

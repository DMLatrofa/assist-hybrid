import asyncio
import threading
import unittest
from contextlib import closing
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import AsyncMock, patch

from hass_api import HomeAssistantInfo, ServiceReceipt, Tool
from models import Entity
from overrides import ENTITY, NameOverrides, Overrides, ScriptOverrides, load, prune_all
from test_named_light_area import AREA, LIGHT, outdoor
from tool_mapping import map_tool_call
from web_server import make_web_server


FIXTURE = Path(__file__).parents[1] / "src" / "benchmark.yaml"
SENTINEL = "PRIVATE_LOG_SENTINEL"


class TesterSafetyTests(unittest.TestCase):
    def setUp(self):
        self.state, self.tool = outdoor()
        self.state.hass.get_home_info = AsyncMock()
        self.state.hass.get_satellite_info = AsyncMock()
        self.state.hass.call_service.return_value = ServiceReceipt(None, False)
        self.fresh = deepcopy(self.state.hass_info)
        self.loop = asyncio.new_event_loop()
        self.thread = threading.Thread(target=self.loop.run_forever)
        self.thread.start()
        self.addCleanup(self._close_loop)
        self.state.loop = self.loop
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.state.overrides_path = Path(directory.name) / "overrides.yaml"
        self.client = make_web_server(self.state, FIXTURE).test_client()
        self.client.environ_base["HTTP_X_ADMIN_CSRF"] = (
            self.client.get("/tools.json").headers["X-Admin-CSRF"]
        )

    def _close_loop(self):
        self.loop.call_soon_threadsafe(self.loop.stop)
        self.thread.join()
        self.loop.close()

    def _preview(self, text="Accendi luce fuori", **extra):
        response = self.client.post("/test", json={"text": text, "language": "it", **extra})
        self.assertEqual(response.status_code, 200, response.json)
        self.assertEqual(response.json["kind"], "action", response.json)
        return response.json["calls"][0]["run_id"]

    def _run(self, token):
        return self.client.post("/test/run", json={"run_id": token})

    def test_direct_lamp_fails_closed_when_topology_changes_or_cannot_be_read(self):
        for scenario in ("second lamp", "replacement", "unreachable"):
            with self.subTest(scenario=scenario):
                token = self._preview()
                fresh = deepcopy(self.fresh)
                replacement = Entity("light.replacement", "Luce fuori", area_id=AREA)
                if scenario == "replacement":
                    del fresh.entities[LIGHT]
                    del fresh.catalog_entities[LIGHT]
                fresh.catalog_entities[replacement.entity_id] = replacement
                self.state.hass.get_home_info.reset_mock()
                self.state.hass.get_home_info.return_value = fresh
                self.state.hass.get_home_info.side_effect = (
                    RuntimeError(SENTINEL) if scenario == "unreachable" else None
                )
                self.assertEqual(self._run(token).status_code, 409)
                self.state.hass.get_home_info.assert_awaited_once()
                self.state.hass.call_service.assert_not_awaited()
                self.assertEqual(self._run(token).status_code, 404)

    def test_direct_lamp_recheck_allows_only_the_original_route(self):
        token = self._preview()
        self.state.hass.get_home_info.return_value = self.fresh
        response = self._run(token)
        self.assertEqual(response.status_code, 200, response.json)
        self.state.hass.get_home_info.assert_awaited_once()
        call = self.state.hass.call_service.call_args
        self.assertEqual(call.args, ("script", "turn_on"))
        self.assertEqual(call.kwargs["target"], {"entity_id": f"script.{self.tool.name}"})
        self.assertEqual(call.kwargs["service_data"], {"variables": {"stanza": AREA, "luminosita": 100}})
        self.assertEqual(call.kwargs["availability"].required, (LIGHT,))
        self.assertEqual(call.kwargs["availability"].areas, ())

    def test_unavailable_direct_lamp_cannot_be_substituted(self):
        token = self._preview()
        self.state.hass.get_home_info.return_value = self.fresh

        async def service(*args, availability, target, **kwargs):
            script_id = target["entity_id"]
            availability.check({script_id: "off", LIGHT: "unavailable"}, script_id)
            self.fail("An unavailable lamp must prevent dispatch")

        self.state.hass.call_service.side_effect = service
        response = self._run(token)
        self.assertEqual(response.status_code, 409)
        self.assertEqual(response.json["error"], "A required target is unavailable in Home Assistant")

    def test_accepted_run_reports_partial_availability(self):
        token = self._preview("Accendi la luce in studio")
        self.state.hass.call_service.return_value = ServiceReceipt(None, True)
        response = self._run(token)
        self.assertEqual(response.status_code, 200, response.json)
        self.assertEqual(response.json, {
            "script_id": f"script.{self.tool.name}", "partial_availability": True,
        })

    def test_timed_out_run_is_cancelled_before_the_blocked_loop_can_dispatch(self):
        token = self._preview("Accendi la luce in studio")
        # A stopped loop accepts scheduling but cannot run the callback until after
        # the web request has already timed out.
        with closing(asyncio.new_event_loop()) as stopped_loop:
            self.state.loop = stopped_loop
            with self.assertLogs("web_server", level="WARNING"):
                with patch("web_server.SCRIPT_CALL_TIMEOUT", 0.01):
                    response = self._run(token)
            self.assertEqual(response.status_code, 502)
            self.assertEqual(response.json["error"], "Could not confirm the script execution")
            stopped_loop.run_until_complete(asyncio.sleep(0))
        self.state.hass.call_service.assert_not_called()
        self.assertEqual(self._run(token).status_code, 404)

    def test_timed_out_in_flight_run_is_cancelled(self):
        token = self._preview("Accendi la luce in studio")
        cancelled = threading.Event()

        async def wait_for_acknowledgement(*args, **kwargs):
            try:
                await asyncio.Future()
            finally:
                cancelled.set()

        self.state.hass.call_service.side_effect = wait_for_acknowledgement
        with self.assertLogs("web_server", level="WARNING"):
            with patch("web_server.SCRIPT_CALL_TIMEOUT", 0.25):
                response = self._run(token)
        self.assertEqual(response.status_code, 502)
        self.assertEqual(response.json["error"], "Could not confirm the script execution")
        self.state.hass.call_service.assert_awaited_once()
        self.assertTrue(cancelled.wait(1))

    def test_tester_logs_omit_satellite_script_field_and_exception_content(self):
        satellite = f"assist_satellite.{SENTINEL}"
        self.state.hass_info.satellites[satellite] = SENTINEL
        self.state.hass.get_satellite_info.side_effect = RuntimeError(SENTINEL)
        with self.assertLogs("web_server", level="WARNING") as logs:
            response = self.client.post("/test", json={"text": SENTINEL, "satellite_id": satellite})
        self.assertEqual(response.status_code, 502)
        self.assertNotIn(SENTINEL, "\n".join(logs.output))

        token = self._preview("Accendi la luce in studio")
        self.state.hass.call_service.side_effect = RuntimeError(SENTINEL)
        with self.assertLogs("web_server", level="WARNING") as logs:
            self.assertEqual(self._run(token).status_code, 502)
        self.assertNotIn(SENTINEL, "\n".join(logs.output))
        self.assertNotIn(f"script.{self.tool.name}", "\n".join(logs.output))

        self.tool.name = SENTINEL
        self.tool.field_kinds[SENTINEL] = ENTITY
        self.tool.tool["function"]["parameters"]["properties"][SENTINEL] = {"type": "string"}
        with patch("web_server._apply_candidate", side_effect=RuntimeError(SENTINEL)) as apply:
            with self.assertLogs("web_server", level="WARNING") as logs:
                response = self.client.post("/names/field", json={
                    "script": SENTINEL, "field": SENTINEL, "names": {},
                })
        self.assertEqual(response.status_code, 500)
        apply.assert_called_once()
        self.assertNotIn(SENTINEL, "\n".join(logs.output))


class MappingLogPrivacyTests(unittest.TestCase):
    def test_mapping_logs_omit_model_output_and_ids(self):
        tool = Tool(
            name=SENTINEL,
            tool={"function": {"name": SENTINEL, "parameters": {"properties": {
                "scalar": {"type": "string"},
                "array": {"type": "array", "items": {"type": "string"}},
                "integer": {"type": "integer"},
            }}}},
            name_map={field: {
                SENTINEL: [f"light.{SENTINEL}"],
                f"ambiguous {SENTINEL}": [f"light.{SENTINEL}", f"light.other_{SENTINEL}"],
            } for field in ("scalar", "array")},
        )
        with self.assertLogs("tool_mapping", level="DEBUG") as logs:
            map_tool_call(tool, {SENTINEL: SENTINEL, "integer": SENTINEL, "scalar": SENTINEL})
            map_tool_call(tool, {"scalar": f"unknown {SENTINEL}", "array": [f"unknown {SENTINEL}"]})
            map_tool_call(tool, {"scalar": f"ambiguous {SENTINEL}", "array": [f"ambiguous {SENTINEL}"]})
        self.assertNotIn(SENTINEL, "\n".join(logs.output))

    def test_pruning_logs_counts_without_identifiers(self):
        current = Overrides(
            scripts=ScriptOverrides(enabled={SENTINEL}),
            names=NameOverrides(by_kind={ENTITY: {f"light.{SENTINEL}": [SENTINEL]}}),
        )
        with self.assertLogs("overrides", level="INFO") as logs:
            self.assertTrue(prune_all(current, [], HomeAssistantInfo({}, {}, {}, {})))
        self.assertNotIn(SENTINEL, "\n".join(logs.output))

    def test_invalid_overrides_logs_omit_values_and_parser_errors(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / f"{SENTINEL}.yaml"
            with self.assertLogs("overrides", level="DEBUG") as logs:
                path.write_text(f"settings:\n  max_tokens: {SENTINEL}\n", encoding="utf-8")
                load(path)
                path.write_text(f"settings: [{SENTINEL}", encoding="utf-8")
                load(path)
        self.assertNotIn(SENTINEL, "\n".join(logs.output))

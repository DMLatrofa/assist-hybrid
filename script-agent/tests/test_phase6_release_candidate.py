import asyncio
import io
import json
import logging
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from conversation import Plan
from diagnostics import Diagnostics, measure, trace_turn
from providers import (CredentialFormatter, ProviderConfig,
                       load_provider_credentials, protect_secrets)
from web_security import read_secret
from web_server import make_web_server


FIXTURE = Path(__file__).parents[1] / "src/benchmark.yaml"
ADMIN_TOKEN = "example-admin-token-for-local-tests-only"
REMOTE = {"REMOTE_ADDR": "192.0.2.12"}
AUTH = {"Authorization": f"Bearer {ADMIN_TOKEN}"}


class AdminAccessTests(unittest.TestCase):
    def setUp(self):
        self.state = SimpleNamespace(session_ttl=900, session_turns=12,
                                     recognizer=SimpleNamespace(ready=True))
        with patch.dict(os.environ, SCRIPT_AGENT_ADMIN_ORIGIN="https://agent.example"):
            self.client = make_web_server(self.state, FIXTURE, admin_token=ADMIN_TOKEN).test_client()

    def test_only_liveness_is_public_and_forwarded_headers_are_ignored(self):
        self.assertEqual(self.client.get("/health", environ_overrides=REMOTE).json, {"status": "ok"})
        for route in ("/", "/status", "/alias", "/names", "/tools.json", "/benchmark",
                        "/test/stt/diagnostics", "/settings/providers", "/diagnostics.json",
                        "/diagnostics/pipeline.json"):
            response = self.client.get(route, environ_overrides=REMOTE, headers={
                "X-Forwarded-For": "127.0.0.1", "X-Forwarded-Host": "localhost",
                "X-Ingress-Path": "/api/hassio_ingress/test"})
            self.assertEqual(response.status_code, 401, route)
            self.assertNotIn("X-Admin-CSRF", response.headers)
        self.assertEqual(self.client.get("/status", base_url="http://untrusted.example",
                                         headers={"X-Forwarded-Host": "localhost"}).status_code, 401)
        self.assertEqual(self.client.get("/status", environ_overrides=REMOTE,
                                         headers={"Authorization": "Bearer wrong"}).status_code, 401)
        self.assertEqual(self.client.get("/status", environ_overrides=REMOTE, auth=("admin", ADMIN_TOKEN)).status_code, 200)
        response = self.client.get("/api/hassio_ingress/test/status", headers={
            "X-Forwarded-Prefix": "/api/hassio_ingress/test"},
            environ_overrides={"REMOTE_ADDR": "172.30.32.2"})
        self.assertEqual(response.status_code, 200)

    def test_csrf_origin_and_admin_response_headers(self):
        status = self.client.get("/status", environ_overrides=REMOTE, headers=AUTH)
        self.assertEqual(status.headers["Cache-Control"], "no-store")
        self.assertIn("frame-ancestors 'self'", status.headers["Content-Security-Policy"])
        csrf = status.headers["X-Admin-CSRF"]
        for route in ("/reload", "/settings", "/test/run", "/settings/providers/test", "/test/stt"):
            response = self.client.post(route, environ_overrides=REMOTE, headers=AUTH)
            self.assertEqual(response.status_code, 403, route)
        headers = {**AUTH, "X-Admin-CSRF": csrf}
        with patch("web_server.ProviderConfig.load", side_effect=AssertionError("unexpected load")):
            response = self.client.post("/settings/providers/test", json={}, environ_overrides=REMOTE,
                                        headers={**headers, "Origin": "https://bad.example",
                                                 "X-Forwarded-Host": "bad.example", "X-Forwarded-Proto": "https"})
            self.assertEqual(response.status_code, 403)
            response = self.client.post("/settings/providers/test", json=[], headers=headers,
                                        environ_overrides=REMOTE)
            self.assertEqual(response.status_code, 400)
            response = self.client.post("/settings/providers/test", data=b"x" * (300 * 1024),
                                        headers=headers, environ_overrides=REMOTE)
            self.assertEqual(response.status_code, 413)
        response = self.client.post("/test/stt", data={"first": (io.BytesIO(b"audio"), "sample.wav")},
                                    headers={**headers, "Origin": "https://agent.example"},
                                    environ_overrides=REMOTE)
        self.assertEqual(response.json, {"error": "STT is not configured"})


class SecretFileTests(unittest.TestCase):
    def test_mounted_credentials_are_endpoint_bound_and_not_written_by_settings(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            home_secret, api_secret = "dummy-home-credential", "dummy-provider-credential"
            (root / "home").write_text(home_secret + "\n")
            endpoint = "https://provider.example/v1"
            (root / "provider-secret").write_text(json.dumps({
                "chat": {"endpoint": endpoint, "api_key": api_secret}}))
            with patch.dict(os.environ, SCRIPT_AGENT_HASS_TOKEN_FILE=str(root / "home"),
                            SCRIPT_AGENT_HASS_TOKEN="legacy",
                            SCRIPT_AGENT_PROVIDER_SECRETS_FILE=str(root / "provider-secret")):
                self.assertEqual(read_secret("SCRIPT_AGENT_HASS_TOKEN"), home_secret)
                credentials = load_provider_credentials()
            provider_path = root / "providers.json"
            ProviderConfig.parse({"mode": "hybrid", "chat": {
                "kind": "api", "mode": "hybrid", "model": "model", "endpoint": endpoint}}).save(provider_path)
            state = SimpleNamespace(session_ttl=900, session_turns=12, provider_path=provider_path,
                                    provider_credentials=credentials,
                                    recognizer=SimpleNamespace(ready=True))
            client = make_web_server(state, FIXTURE, admin_token=ADMIN_TOKEN).test_client()
            response = client.get("/settings/providers")
            headers = {"X-Admin-CSRF": response.headers["X-Admin-CSRF"]}
            data = response.json
            self.assertTrue(data["keys_managed"])
            self.assertTrue(data["config"]["chat"]["has_key"])
            self.assertNotIn(api_secret, response.get_data(as_text=True))
            with patch("web_server.OpenAIProvider") as provider:
                self.assertEqual(client.post("/settings/providers/test", json={"role": "chat"},
                                             headers=headers).status_code, 200)
                self.assertEqual(provider.call_args.args[0].api_key, api_secret)
            data["config"]["chat"]["endpoint"] = "https://changed.example/v1"
            response = client.post("/settings/providers", json=data, headers=headers)
            self.assertEqual(response.status_code, 200)
            self.assertFalse(response.json["config"]["chat"]["has_key"])
            self.assertNotIn(api_secret, provider_path.read_text())

    def test_log_formatter_masks_error_and_arguments(self):
        secret = "dummy-credential-that-must-not-leak"
        protect_secrets([secret])
        stream = io.StringIO()
        handler = logging.StreamHandler(stream)
        handler.setFormatter(CredentialFormatter())
        logger = logging.Logger("test-redaction")
        logger.addHandler(handler)
        try:
            raise ValueError(f"upstream error using {secret}")
        except ValueError:
            logger.exception("request with token %s failed", secret)
        self.assertNotIn(secret, stream.getvalue())
        self.assertIn("upstream error using [redacted]", stream.getvalue())


class DiagnosticsTests(unittest.TestCase):
    def test_export_excludes_inputs_retains_outcomes_and_expires(self):
        now = [0]
        state = SimpleNamespace(diagnostics=Diagnostics(maximum=1, ttl=30, clock=lambda: now[0]),
                                session_ttl=900, session_turns=12,
                                recognizer=SimpleNamespace(ready=True))

        async def sample():
            with measure("chat-primary", "api"):
                pass
            return Plan("accepted", "sample private transcript", issues=["unrecognized-words:private text"],
                        results=[{"script": "script.some_private_id", "status": "accepted"}],
                        stt={"corrected": ["private correction one", "private correction two"]})

        asyncio.run(trace_turn(state, "live", sample))
        asyncio.run(trace_turn(state, "live", sample))
        client = make_web_server(state, FIXTURE, admin_token=ADMIN_TOKEN).test_client()
        response = client.get("/diagnostics.json")
        self.assertNotIn("private", response.get_data(as_text=True))
        event, = response.json["events"]
        self.assertEqual(event["issues"], ["unrecognized-words"])
        self.assertEqual(event["calls"], ["accepted"])
        self.assertEqual(event["corrections"], 2)
        self.assertEqual(event["stages"][0]["provider"], "api")
        page = client.get("/diagnostics")
        self.assertEqual(page.status_code, 200)
        html = page.get_data(as_text=True)
        self.assertIn("read-timings", html)
        nonce = page.headers["Content-Security-Policy"].split("'nonce-")[1].split("'")[0]
        self.assertGreaterEqual(html.count("<script"), 2)
        self.assertEqual(html.count("<script"), html.count(f'<script nonce="{nonce}"'))
        now[0] = 30
        self.assertEqual(client.get("/diagnostics.json").json, {"events": []})

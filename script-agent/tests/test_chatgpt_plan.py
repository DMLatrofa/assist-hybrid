"""Offline account, browser callback and tool boundaries. No household data."""
from concurrent.futures import ThreadPoolExecutor, wait
import json
import os
from pathlib import Path
import tempfile
from threading import Event
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
from urllib.parse import parse_qs, urlsplit

from cryptography.hazmat.primitives.asymmetric import rsa
from flask import Flask
import httpx
import jwt

import chatgpt_plan as cp
import chatgpt_web
from providers import ChatRouter, ProviderConfig, ProviderError, TerminalReply, initial_providers
from web_security import install_admin_security
from web_server import make_web_server

PLAN = {"kind": "chatgpt", "model": "auto"}
GPT = {"kind": "api", "endpoint": cp.API, "protocol": "openai", "model": "gpt-transcribe"}
ASR = {"kind": "api", "endpoint": "https://api.deepseek.com/v1", "protocol": "deepseek"}
FALLBACK = {"kind": "local", "endpoint": "http://127.0.0.1:8080/v1", "model": "fallback"}
ORIGIN = "http://127.0.0.1:15026"


class PlanTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.key = rsa.generate_private_key(public_exponent=65537, key_size=2048)

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.plan = cp.ChatGPTPlan(tmp.name)
        self.sent = []
        self.scope = cp.SCOPE
        self.subject = "sample"
        self.output = [{"type": "message", "content": [{"type": "output_text", "text": "OK"}]}]
        self.event = "response.completed"
        self.stream_events = None
        self.exchange_error = self.refresh_error = self.refresh_scope = self.responses_error = None
        self.models_error = None
        self.transport = httpx.MockTransport(self.respond)
        stub = patch.object(cp, "_client", lambda *args: httpx.Client(transport=self.transport))
        stub.start()
        self.addCleanup(stub.stop)
        self.app = Flask(__name__)
        install_admin_security(self.app, "x"*32)
        chatgpt_web.install(self.app, self.plan)
        self.app.add_url_rule("/settings", "settings_page", lambda: "settings")
        self.client = self.app.test_client()
        self.headers = {"Authorization": "Bearer " + "x"*32}
        resp = self.client.get("/settings", base_url=ORIGIN, headers=self.headers)
        self.headers["X-Admin-CSRF"] = resp.headers["X-Admin-CSRF"]

    def respond(self, request):
        self.sent.append(request)
        url = str(request.url)
        if url == cp.TOKEN:
            form = parse_qs(request.content.decode())
            self.assertEqual(form["client_id"], ["issued"])
            self.assertEqual(form["resource"], [cp.API])
            values = dict(access_token="opaque-access", refresh_token="opaque-refresh",
                          expires_in=3600, token_type="Bearer")
            if form["grant_type"] == ["refresh_token"]:
                self.assertEqual(form["refresh_token"], ["opaque-refresh"])
                if self.refresh_error:
                    status, payload = self.refresh_error
                    return httpx.Response(status, json=payload)
                values["refresh_token"] = "rotated"
                if self.refresh_scope is not None:
                    values["scope"] = self.refresh_scope
                return httpx.Response(200, json=values)
            self.assertEqual(form["redirect_uri"], [ORIGIN + "/auth/callback"])
            if self.exchange_error:
                status, payload = self.exchange_error
                return httpx.Response(status, json=payload)
            claims = dict(iss=cp.AUTH, sub=self.subject, aud="issued",
                          nonce=self.nonce, exp=int(time.time())+600)
            token = jwt.encode(claims, self.key, algorithm="RS256", headers={"kid": "demo"})
            return httpx.Response(200, json=dict(values, scope=self.scope, id_token=token))
        if url == cp.AUTH+"/.well-known/jwks.json":
            public = jwt.algorithms.RSAAlgorithm.to_jwk(self.key.public_key(), as_dict=True)
            return httpx.Response(200, json={"keys": [dict(public, kid="demo")]})
        if url == cp.AUTH+"/.well-known/openid-configuration":
            return httpx.Response(200, json={"revocation_endpoint": cp.AUTH+"/revoke"})
        if url == cp.AUTH+"/revoke":
            return httpx.Response(200)
        self.assertEqual(request.headers["Authorization"], "Bearer opaque-access")
        if url == cp.API+"/models":
            if self.models_error:
                status, payload = self.models_error
                return httpx.Response(status, json=payload)
            return httpx.Response(200, json={"models": [
                {"visibility": "list", "slug": "one", "display_name": "One"},
                {"visibility": "hidden", "slug": "two", "display_name": "Two"}]})
        self.assertEqual(url, cp.API+"/responses")
        data = {"type": self.event, "response": {"status": "completed", "output": self.output}}
        if self.responses_error:
            status, body = self.responses_error
            if status != 200:
                return httpx.Response(status, json=body, headers={"x-request-id": "fake-request"})
            data.update(body)
        stream = "".join("data: "+json.dumps(event)+"\n\n" for event in self.stream_events or [data])
        return httpx.Response(200, content=stream)

    def settings(self, action):
        return self.client.post("/settings/chatgpt", json={"action": action},
                                base_url=ORIGIN, headers=self.headers)

    def chat(self):
        config = ProviderConfig.parse({"mode": "hybrid", "chat": PLAN})
        return self.plan.provider(config.chat).chat("hello", [])

    def router(self, fallback):
        config = ProviderConfig.parse({"mode": "hybrid", "chat": PLAN, "chat_fallback": FALLBACK})
        return ChatRouter(config, factory=lambda profile:
                          self.plan.provider(profile) if profile.kind == "chatgpt" else fallback)

    def start(self, action="connect"):
        result = self.settings(action)
        args = parse_qs(urlsplit(result.json["url"]).query)
        self.nonce = args["nonce"][0]
        self.assertEqual(args["code_challenge_method"], ["S256"])
        self.args = args
        return dict(state=args["state"][0], client_id="issued", code="sample")

    def finish(self, params):
        result = self.client.get("/auth/callback", query_string=params, base_url=ORIGIN,
                                 headers=self.headers)
        self.assertEqual(result.status_code, 303)
        return result.location.split("#")[-1]

    def test_oauth_refresh_reauthorization_and_sign_out(self):
        self.assertEqual(self.finish(self.start()), "chatgpt-welcome")
        host = self.args["ext_agent_host_id"]
        self.assertEqual(self.args["client_id"], [cp.NEW])
        self.assertFalse(self.plan.path.stat().st_mode & 0o077)
        self.assertEqual(self.plan.status(), {"connected": True, "state": "connected",
                                             "models": [{"slug": "one", "name": "One"}]})
        self.plan._save(dict(self.plan._read(), expires=0))
        self.plan.models()
        self.assertEqual(self.plan._read()["refresh_token"], "rotated")
        self.assertTrue(self.plan.sign_out())
        self.assertNotIn("opaque", self.plan.path.read_text())
        self.assertEqual(self.finish(self.start()), "chatgpt-connected")
        self.assertEqual(self.args["ext_agent_host_id"], host)
        self.assertEqual(self.args["client_id"], ["issued"])
        self.assertNotIn("prompt", self.args)
        self.subject = "other"
        self.assertEqual(self.finish(self.start()), "chatgpt-error")
        self.assertEqual(self.plan._read()["subject"], "sample")

    def test_wrong_state_nonce_missing_scope_and_callback_replay(self):
        params = self.start()
        self.assertEqual(self.finish(dict(params, state="wrong")), "chatgpt-error")
        self.assertFalse(self.sent)
        self.nonce = "wrong"
        self.assertEqual(self.finish(params), "chatgpt-error")
        self.assertEqual(self.finish(params), "chatgpt-error")
        self.scope = "openid email"
        self.assertEqual(self.finish(self.start()), "chatgpt-consent-required")
        self.assertFalse(self.plan.status()["connected"])
        self.assertEqual(self.plan._read()["subject"], "sample")
        self.assertEqual(self.plan._read()["client_id"], "issued")

    def test_reduced_reauthorization_disables_existing_plan_and_can_restore_it(self):
        self.assertEqual(self.finish(self.start()), "chatgpt-welcome")
        host = self.args["ext_agent_host_id"]
        self.assertEqual(self.chat(), "OK")
        self.scope = "openid profile email"
        self.assertEqual(self.finish(self.start()), "chatgpt-consent-required")
        self.assertEqual(self.plan._read(), {
            "client_id": "issued", "ext_agent_host_id": host[0], "subject": "sample",
            "state": "consent-required",
        })
        count = len(self.sent)
        with self.assertRaises(ProviderError):
            self.chat()
        self.assertEqual(len(self.sent), count)
        self.scope = cp.SCOPE
        self.assertEqual(self.finish(self.start("enable-plan")), "chatgpt-connected")
        self.assertEqual(self.args["prompt"], ["consent"])
        self.assertEqual(self.args["client_id"], ["issued"])
        self.assertEqual(self.args["ext_agent_host_id"], host)
        self.assertEqual(self.args["scope"], [cp.SCOPE])
        self.assertEqual(self.chat(), "OK")

    def test_failed_exchange_does_not_replace_verified_session(self):
        self.finish(self.start())
        original = self.plan._read()
        for error in [(503, {"detail": "Temporary outage"}), (400, {"error": "invalid_grant"})]:
            with self.subTest(error=error):
                self.exchange_error = error
                params = self.start()
                self.assertEqual(self.finish(params), "chatgpt-error")
                count = len(self.sent)
                self.assertEqual(self.finish(params), "chatgpt-error")
                self.assertEqual(len(self.sent), count)
                self.assertEqual(self.plan._read(), original)
                self.assertEqual(self.chat(), "OK")

    def test_disconnect_after_reduced_consent_does_not_claim_remote_revocation(self):
        self.scope = "openid offline_access"
        self.assertEqual(self.finish(self.start()), "chatgpt-consent-required")
        disconnected = self.settings("disconnect").json
        self.assertEqual(disconnected["state"], "signed-out")
        self.assertFalse(disconnected["revoked"])

    def test_invalid_access_token_stops_requests_until_new_sign_in(self):
        for endpoint in ("responses", "models"):
            with self.subTest(endpoint=endpoint):
                self.finish(self.start())
                original = self.plan._read()
                count = len(self.sent)
                setattr(self, endpoint + "_error", (401, {"error": {"code": "invalid_token"}}))
                with self.assertRaises(ProviderError):
                    (self.chat if endpoint == "responses" else self.plan.models)()
                self.assertEqual(self.plan.status(), {
                    "connected": False, "state": "sign-in-required", "models": [],
                })
                self.assertEqual(self.plan._read()["client_id"], original["client_id"])
                self.assertNotIn("refresh_token", self.plan._read())
                self.assertNotIn("access_token", self.plan._read())
                with self.assertRaises(ProviderError):
                    self.chat()
                self.assertEqual(len(self.sent), count + 1)
                setattr(self, endpoint + "_error", None)
                self.assertEqual(self.finish(self.start()), "chatgpt-connected")
                self.assertEqual(self.chat(), "OK")

    def test_unclassified_auth_failure_preserves_session(self):
        self.finish(self.start())
        original = self.plan._read()
        self.responses_error = 401, {"detail": "Temporary failure"}
        with self.assertRaises(ProviderError):
            self.chat()
        self.assertEqual(self.plan._read(), original)
        self.responses_error = None
        self.assertEqual(self.chat(), "OK")

    def test_invalid_token_from_earlier_request_cannot_clear_rotated_credentials(self):
        self.finish(self.start())
        self.responses_error = 401, {"error": {"code": "invalid_token"}}
        read = cp._stream

        def delayed_error(*args):
            # Another worker refreshed while the old response was in flight.
            self.plan._save(dict(self.plan._read(), access_token="new-access", refresh_token="new-refresh"))
            return read(*args)

        with patch.object(cp, "_stream", delayed_error), self.assertRaises(ProviderError):
            self.chat()
        self.assertEqual(self.plan._read()["access_token"], "new-access")
        self.assertEqual(self.plan.status()["state"], "connected")

    def test_invalid_refresh_disables_plan_and_reuses_registration_on_sign_in(self):
        for code in sorted(cp.INVALID_REFRESH):
            with self.subTest(code=code):
                self.finish(self.start())
                original = self.plan._read()
                self.plan._save(dict(original, expires=0))
                self.refresh_error = 400, {"error": {"code": code}}
                with self.assertRaises(ProviderError):
                    self.chat()
                self.assertEqual(self.plan.status(), {
                    "connected": False, "models": [], "state": "sign-in-required",
                })
                self.assertEqual(self.plan._read(), {
                    "client_id": "issued", "subject": "sample", "state": "sign-in-required",
                    "ext_agent_host_id": original["ext_agent_host_id"],
                })
                count = len(self.sent)
                with self.assertRaises(ProviderError):
                    self.chat()
                self.assertEqual(len(self.sent), count)
                self.assertEqual(self.finish(self.start()), "chatgpt-connected")
                self.assertEqual(self.args["client_id"], ["issued"])
                self.assertNotIn("prompt", self.args)

    def test_refresh_preserves_credentials_during_outage_and_handles_reduced_scope(self):
        self.finish(self.start())
        expired = dict(self.plan._read(), expires=0)
        self.plan._save(expired)
        self.refresh_error = 503, {"detail": "Temporary outage"}
        with self.assertRaises(ProviderError):
            self.chat()
        self.assertEqual(self.plan._read(), expired)
        self.refresh_error = None
        self.refresh_scope = "openid profile email"
        with self.assertRaises(ProviderError):
            self.chat()
        self.assertEqual(self.plan.status()["state"], "consent-required")
        self.assertNotIn("refresh_token", self.plan._read())

    def test_usage_limit_pauses_requests_until_resumed(self):
        self.finish(self.start())
        errors = [(429, {"error": {"code": cp.USAGE_LIMIT}}),
                  (200, {"type": "error", "code": cp.USAGE_LIMIT}),
                  (200, {"type": "response.failed", "response": {"error": {"code": cp.USAGE_LIMIT}}})]
        for status, body in errors:
            with self.subTest(status=status, body=body):
                self.responses_error = status, body
                with self.assertRaises(ProviderError) as failure:
                    self.chat()
                self.assertEqual(failure.exception.status, status)
                self.assertEqual(failure.exception.code, cp.USAGE_LIMIT)
                if status == 429:
                    self.assertEqual(failure.exception.request_id, "fake-request")
                self.assertEqual(self.plan.status()["state"], "usage-limit")
                self.assertTrue(self.plan.status()["connected"])
                count = len(self.sent)
                with self.assertRaisesRegex(ProviderError, "chatgpt.com/settings/usage"):
                    self.chat()
                self.assertEqual(len(self.sent), count)
                self.assertEqual(self.settings("resume").json["state"], "connected")
        self.responses_error = None
        self.assertEqual(self.chat(), "OK")

    def test_server_error_can_fall_back_while_session_lock_is_busy(self):
        self.finish(self.start())
        streaming, proceed = Event(), Event()
        fallback = Mock()
        fallback.chat.return_value = "Fallback answer"

        class Stream(httpx.SyncByteStream):
            def __iter__(self):
                streaming.set()
                if proceed.wait(5):
                    yield b'data: {"type":"error","code":"server_error"}\n\n'

        self.transport = httpx.MockTransport(lambda request: httpx.Response(200, stream=Stream()))
        with ThreadPoolExecutor(1) as pool:
            reply = pool.submit(self.router(fallback).chat, "hello", [])
            self.assertTrue(streaming.wait(5))
            with self.plan.lock:  # A concurrent model refresh is still pending.
                proceed.set()
                self.assertIn(reply, wait([reply], timeout=2).done)
                self.assertEqual(reply.result(), "Fallback answer")

    def test_account_errors_survive_expired_request_deadline(self):
        for status, code, state in [(429, cp.USAGE_LIMIT, "usage-limit"),
                                    (401, "invalid_token", "sign-in-required")]:
            with self.subTest(code=code):
                self.finish(self.start())
                self.responses_error = status, {"error": {"code": code}}
                with patch.object(cp, "time", wraps=time) as clock:
                    clock.monotonic.return_value = 100

                    def delayed(request):
                        response = self.respond(request)
                        clock.monotonic.return_value = 131
                        return response

                    self.transport = httpx.MockTransport(delayed)
                    with self.assertRaises(ProviderError):
                        self.chat()
                self.transport = httpx.MockTransport(self.respond)
                self.assertEqual(self.plan.status()["state"], state)
                self.responses_error = None
                count = len(self.sent)
                with self.assertRaises(ProviderError):
                    self.chat()
                self.assertEqual(len(self.sent), count)
                self.plan.resume()

    def test_non_plan_rate_limit_keeps_chatgpt_available(self):
        self.finish(self.start())
        self.responses_error = 429, {"error": {"code": "rate_limit_exceeded"}}
        with self.assertRaises(ProviderError):
            self.chat()
        self.assertEqual(self.plan.status()["state"], "connected")
        self.responses_error = None
        self.assertEqual(self.chat(), "OK")

    def test_usage_limit_on_model_refresh_pauses_chat_until_resumed(self):
        self.finish(self.start())
        self.models_error = 429, {"error": {"code": cp.USAGE_LIMIT}}
        self.assertEqual(self.settings("models").status_code, 400)
        self.assertEqual(self.plan.status()["state"], "usage-limit")
        count = len(self.sent)
        with self.assertRaises(ProviderError):
            self.chat()
        self.assertEqual(len(self.sent), count)
        self.assertEqual(self.settings("resume").json["state"], "connected")
        self.assertEqual(self.chat(), "OK")

    def test_sign_out_cancels_preparing_request(self):
        self.finish(self.start())
        preparing, proceed = Event(), Event()
        build = cp.responses_payload
        fallback = Mock()
        router = self.router(fallback)

        def delayed_build(payload):
            preparing.set()
            self.assertTrue(proceed.wait(5))
            return build(payload)

        with patch.object(cp, "responses_payload", delayed_build), ThreadPoolExecutor(1) as pool:
            reply = pool.submit(router.chat, "hello", [{"user": "previous", "assistant": "answer"}])
            try:
                self.assertTrue(preparing.wait(5))
                self.assertTrue(self.plan.sign_out())
            finally:
                proceed.set()
            self.assertEqual(reply.result(5), "The ChatGPT session changed. Please try again.")
        fallback.chat.assert_not_called()
        self.assertFalse(any(request.url.path == "/v1/responses" for request in self.sent))

    def test_sign_out_discards_late_tool_calls(self):
        self.finish(self.start())
        streaming, proceed = Event(), Event()
        read = cp._stream

        def delayed_read(*args):
            streaming.set()
            self.assertTrue(proceed.wait(5))
            return read(*args)

        self.output = [{"type": "function_call", "call_id": "call_1", "namespace": "home",
                        "name": "light", "arguments": "{}"}]
        provider = self.plan.provider(ProviderConfig.parse({"mode": "hybrid", "tools": PLAN}).tools)
        provider.reload([{"type": "function", "function": {"name": "light"}}])
        with patch.object(cp, "_stream", delayed_read), ThreadPoolExecutor(1) as pool:
            reply = pool.submit(provider.get_tool_calls_with_history, "turn off", "en", [])
            try:
                self.assertTrue(streaming.wait(5))
                self.assertTrue(self.plan.sign_out())
                self.assertEqual(self.finish(self.start()), "chatgpt-connected")
            finally:
                proceed.set()
            self.assertEqual(reply.result(5), ([], "The ChatGPT session changed. Please try again."))

    def test_refusal_returns_text_without_chat_fallback_or_tool_calls(self):
        self.finish(self.start())
        fallback = Mock()
        router = self.router(fallback)
        self.output = [{"type": "message", "content": [
            {"type": "refusal", "refusal": "I cannot help with that request."},
        ]}]
        self.assertEqual(router.chat("hello", [{"user": "previous", "assistant": "answer"}]),
                         "I cannot help with that request.")
        fallback.chat.assert_not_called()
        self.output.insert(0, {"type": "function_call", "call_id": "call_1", "namespace": "home",
                               "name": "light", "arguments": "{}"})
        provider = self.plan.provider(ProviderConfig.parse({"mode": "hybrid", "tools": PLAN}).tools)
        provider.reload([{"type": "function", "function": {"name": "light"}}])
        self.assertEqual(provider.get_tool_calls_with_history("turn off", "en", []),
                         ([], "I cannot help with that request."))

    def test_interrupted_refusal_never_sends_history_to_fallback(self):
        self.finish(self.start())
        part = {"type": "refusal", "refusal": "Declined."}
        delta = {"type": "response.refusal.delta", "delta": "Decli"}
        done = {"type": "response.refusal.done", "refusal": "Declined."}
        incomplete = {"type": "response.incomplete", "response": {"status": "incomplete", "output": [
            {"type": "message", "status": "incomplete", "content": [part]}]}}
        for events in ([done], [delta], [delta, done], [incomplete],
                       [{"type": "response.content_part.added", "part": {"type": "refusal"}}]):
            with self.subTest(events=events):
                self.stream_events = events
                fallback = Mock()
                result = self.router(fallback).chat("hello", [{"user": "previous", "assistant": "answer"}])
                fallback.chat.assert_not_called()
                self.assertIsInstance(result, TerminalReply)
                if done in events:
                    self.assertEqual(result, "Declined.")

    def test_refusal_with_usage_limit_stops_fallback_and_pauses_plan(self):
        self.finish(self.start())
        part = {"type": "refusal", "refusal": "Declined."}
        delta = {"type": "response.refusal.delta", "delta": "Decli"}
        quota = {"type": "error", "code": cp.USAGE_LIMIT}
        failed = {"type": "response.failed", "response": {
            "status": "failed", "error": {"code": cp.USAGE_LIMIT},
            "output": [{"type": "message", "content": [part]}]}}
        done = {"type": "response.refusal.done", "refusal": "Declined."}
        for events in ([delta, quota], [done, quota], [failed]):
            with self.subTest(events=events):
                self.stream_events = events
                fallback = Mock()
                reply = self.router(fallback).chat("hello", [])
                self.assertIsInstance(reply, TerminalReply)
                if events != [delta, quota]:
                    self.assertEqual(reply, "Declined.")
                fallback.chat.assert_not_called()
                self.assertEqual(self.plan.status()["state"], "usage-limit")
                count = len(self.sent)
                with self.assertRaises(ProviderError):
                    self.chat()
                self.assertEqual(len(self.sent), count)
                self.plan.resume()

    def test_refusal_stays_terminal_if_the_quota_pause_cannot_be_saved(self):
        self.finish(self.start())
        self.stream_events = [{"type": "response.refusal.delta", "delta": "Decli"},
                              {"type": "error", "code": cp.USAGE_LIMIT}]
        fallback = Mock()
        with patch.object(self.plan, "_save", side_effect=OSError("disk full")):
            reply = self.router(fallback).chat("hello", [])
        self.assertIsInstance(reply, TerminalReply)
        fallback.chat.assert_not_called()

    def test_content_filter_stops_fallback_without_blocking_ordinary_failures(self):
        self.finish(self.start())
        history = [{"user": "previous", "assistant": "answer"}]
        for filtered in (True, False):
            code = "content_filter" if filtered else "server_error"
            reason = "content_filter" if filtered else "max_output_tokens"
            errors = [
                (400 if filtered else 503, {"error": {"code": code}}),
                (200, {"type": "error", "code": code}),
                (200, {"type": "response.failed", "response": {
                    "status": "failed", "error": {"code": code}, "output": []}}),
                (200, {"type": "response.incomplete", "response": {
                    "status": "incomplete", "incomplete_details": {"reason": reason}, "output": []}}),
            ]
            for status, body in errors:
                with self.subTest(status=status, body=body):
                    self.responses_error = status, body
                    fallback = Mock()
                    fallback.chat.return_value = "Fallback answer"
                    reply = self.router(fallback).chat("hello", history)
                    if filtered:
                        fallback.chat.assert_not_called()
                        self.assertIsInstance(reply, TerminalReply)
                    else:
                        self.assertEqual(reply, "Fallback answer")
                        fallback.chat.assert_called_once_with("hello", history, "")

    def test_refusal_and_session_change_are_terminal_for_the_tool_coordinator(self):
        self.finish(self.start())
        profile = ProviderConfig.parse({"mode": "hybrid", "tools": PLAN}).tools
        payload = {"model": "auto", "messages": [
            {"role": "system", "content": "Use tools."}, {"role": "user", "content": "Turn off."},
        ], "tools": [{"type": "function", "function": {"name": "light"}}]}

        def terminal():
            return self.plan.transport(profile, payload)["choices"][0]["message"].get("terminal", False)

        self.assertFalse(terminal())
        self.output = [{"type": "message", "content": [{"type": "refusal", "refusal": "Declined."}]}]
        self.assertTrue(terminal())
        self.output = [{"type": "function_call", "call_id": "id", "namespace": "home",
                        "name": "light", "arguments": "{}"}]
        read = cp._stream

        def sign_out(*args):
            self.plan.sign_out()
            return read(*args)

        with patch.object(cp, "_stream", sign_out):
            self.assertTrue(terminal())

    def test_settings_tools_probe_requires_one_synthetic_tool_call(self):
        self.finish(self.start())
        path = self.plan.path.with_name("providers.json")
        ProviderConfig.parse({"mode": "hybrid", "tools": PLAN}).save(path)
        state = SimpleNamespace(provider_path=path, chatgpt_plan=self.plan, hass=Mock(),
                                session_ttl=900, session_turns=12)
        fixture = Path(__file__).parents[1] / "src/benchmark.yaml"
        client = make_web_server(state, fixture, admin_token="x"*32).test_client()
        headers = {"Authorization": self.headers["Authorization"]}
        status = client.get("/settings/chatgpt", base_url=ORIGIN, headers=headers)
        headers["X-Admin-CSRF"] = status.headers["X-Admin-CSRF"]

        call = {"type": "function_call", "call_id": "call_1", "namespace": "home",
                "name": "connection_probe", "arguments": "{}"}
        cases = [
            ("text only", self.output, 400),
            ("refusal", [{"type": "message", "content": [{"type": "refusal", "refusal": "Declined."}]}], 400),
            ("unexpected arguments", [dict(call, arguments='{"unexpected":true}')], 400),
            ("multiple calls", [call, dict(call, call_id="call_2")], 400),
            ("expected call", [call], 200),
        ]
        for label, output, expected in cases:
            with self.subTest(label=label):
                self.output = output
                result = client.post("/settings/providers/test", base_url=ORIGIN,
                                     headers=headers, json={"role": "tools"})
                self.assertEqual(result.status_code, expected)
                body = json.loads(self.sent[-1].content)
                self.assertEqual(body["input"], [{
                    "role": "user", "content": "Call connection_probe once with no arguments.",
                }])
                self.assertEqual(len(body["tools"]), 1)
                namespace = body["tools"][0]
                self.assertEqual((namespace["type"], namespace["name"]), ("namespace", "home"))
                self.assertEqual([tool["name"] for tool in namespace["tools"]], ["connection_probe"])
        self.assertEqual(state.hass.mock_calls, [])

    def test_loopback_and_csrf(self):
        for origin, headers, code in [(ORIGIN, {}, 403), ("http://example.org", self.headers, 400)]:
            result = self.client.post("/settings/chatgpt", base_url=origin, headers=headers,
                                      json={"action": "connect"})
            self.assertEqual(result.status_code, code)

    def test_tool_namespace_stream_and_fallback_safety(self):
        self.finish(self.start())
        provider = self.plan.provider(ProviderConfig.parse({"mode": "hybrid", "tools": PLAN}).tools)
        self.assertEqual(provider.chat("hello", []), "OK")
        body = json.loads(self.sent[-1].content)
        self.assertNotIn("tools", body)
        self.assertEqual(body["model"], "one")
        self.assertTrue(body["stream"])
        self.assertFalse(body["store"])
        provider.reload([{"type":"function", "function":{"name":"light"}}])
        self.output = [{"type":"function_call","call_id":"call_1","namespace":"home","name":"light","arguments":"{}"}]
        def call():
            return provider.get_tool_calls_with_history("turn off", "en", [])
        self.assertEqual(call(), ([("light", {})], ""))
        self.assertEqual(json.loads(self.sent[-1].content)["tools"][0]["type"], "namespace")
        message = cp._completed({"status":"completed", "output":self.output}, {"light"})["choices"][0]["message"]
        payload = cp.responses_payload({"model":"one", "messages":[{"role":"system","content":"read only"},
            dict(message, role="assistant"), {"role":"tool","tool_call_id":"call_1","content":"ok"}]})
        self.assertEqual([x["type"] for x in payload["input"]], ["function_call", "function_call_output"])
        self.assertEqual([x["call_id"] for x in payload["input"]], ["call_1", "call_1"])
        for event in ("response.output_item.done", "response.failed", "response.incomplete"):
            self.event = event
            with self.assertRaises(ProviderError):
                call()
        self.event = "response.completed"
        self.output[0]["name"] = "unknown"
        with self.assertRaises(ProviderError):
            call()
        self.plan.sign_out()
        count = len(self.sent)
        with self.assertRaises(ProviderError):
            call()
        self.assertEqual(len(self.sent), count)

    def test_new_chatgpt_profiles_use_luna_low_for_tools_and_conversation(self):
        with patch.dict(os.environ, HYBRID_START_CHATGPT="true"):
            config = ProviderConfig.parse(initial_providers())
        self.finish(self.start())
        tools = self.plan.provider(config.tools)
        tools.reload([{"type": "function", "function": {"name": "light"}}])
        tools.get_tool_calls_with_history("Turn on the light", "en", [])
        tool_request = json.loads(self.sent[-1].content)
        self.assertIn("tools", tool_request)
        self.assertEqual(self.plan.provider(config.chat).chat("hello", []), "OK")
        for body in [tool_request, json.loads(self.sent[-1].content)]:
            self.assertEqual(body["model"], "gpt-6-luna")
            self.assertEqual(body["reasoning"], {"effort": "low"})

    def test_saved_chatgpt_choices_keep_their_own_reasoning_defaults(self):
        self.finish(self.start())
        self.plan.models()
        with patch.dict(os.environ, HYBRID_START_CHATGPT="true"):
            for model in ["auto", "one"]:
                cfg = ProviderConfig.parse(dict(mode="hybrid", chat=dict(PLAN, model=model)))
                self.assertEqual(self.plan.provider(cfg.chat).chat("hello", []), "OK")
                body = json.loads(self.sent[-1].content)
                self.assertEqual(body["model"], "one")
                self.assertNotIn("reasoning", body)

    def test_local_mode_rejects_plan_and_keys_are_isolated(self):
        for data in [dict(chat=PLAN), dict(mode="hybrid", tools=dict(PLAN, endpoint=cp.API)),
                     dict(mode="hybrid", chat=dict(PLAN, api_key="key")),
                     dict(mode="hybrid", stt={"primary":PLAN})]:
            with self.assertRaises(ValueError):
                ProviderConfig.parse(data)
        with patch.dict(os.environ, HYBRID_START_CHATGPT="true"):
            self.assertEqual(ProviderConfig.parse(initial_providers()).tools.kind, "chatgpt")
        for a,b in [(ASR,GPT),(GPT,ASR)]:
            config = ProviderConfig.parse(dict(mode="api", tools=PLAN, chat=PLAN, stt=dict(primary=a, fallback=b)))
            saved = Path(self.plan.path).with_name("providers.json")
            config.save(saved)
            slots = {"stt_openai": dict(endpoint=cp.API, api_key="gpt-key"),
                     "stt_deepseek": dict(endpoint=ASR["endpoint"], api_key="asr-key")}
            speech = config.with_file_credentials(slots).stt
            self.assertEqual(speech.primary.api_key, "gpt-key" if a == GPT else "asr-key")
            self.assertEqual(speech.fallback.api_key, "gpt-key" if b == GPT else "asr-key")
            mismatched = ProviderConfig.parse(dict(mode="hybrid",
                stt=dict(primary=dict(GPT, endpoint=ASR["endpoint"]))))
            self.assertFalse(mismatched.with_file_credentials(slots).stt.primary.api_key)
            loaded = ProviderConfig.load(saved).with_file_credentials({**slots,
                "chat": dict(endpoint=cp.API, api_key="never"),
                "stt_primary": dict(endpoint=a["endpoint"], api_key="first-key"),
                "stt_fallback": dict(endpoint=b["endpoint"], api_key="second-key")})
            self.assertFalse(loaded.chat.api_key)
            self.assertEqual(loaded.stt.primary.api_key, "first-key")
            self.assertEqual(loaded.stt.fallback.api_key, "second-key")
            self.assertNotIn("-key", json.dumps(loaded.public()))
            self.assertFalse(config.with_file_credentials({
                "stt_primary": dict(endpoint=b["endpoint"], api_key="wrong")}).stt.primary.api_key)

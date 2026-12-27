"""Offline account, browser callback and tool boundaries. No household data."""
import json
import os
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch
from urllib.parse import parse_qs, urlsplit

from cryptography.hazmat.primitives.asymmetric import rsa
from flask import Flask
import httpx
import jwt

import chatgpt_plan as cp
import chatgpt_web
from providers import ProviderConfig, ProviderError, initial_providers
from web_security import install_admin_security

PLAN = {"kind": "chatgpt", "model": "auto"}
GPT = {"kind": "api", "endpoint": cp.API, "protocol": "openai", "model": "gpt-transcribe"}
ASR = {"kind": "api", "endpoint": "https://api.deepseek.com/v1", "protocol": "deepseek"}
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
                return httpx.Response(200, json=dict(values, refresh_token="rotated"))
            self.assertEqual(form["redirect_uri"], [ORIGIN + "/auth/callback"])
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
            return httpx.Response(200, json={"models": [
                {"visibility": "list", "slug": "one", "display_name": "One"},
                {"visibility": "hidden", "slug": "two", "display_name": "Two"}]})
        self.assertEqual(url, cp.API+"/responses")
        data = {"type": self.event, "response": {"status": "completed", "output": self.output}}
        return httpx.Response(200, content="data: "+json.dumps(data)+"\n\n")

    def start(self):
        result = self.client.post("/settings/chatgpt", json={"action": "connect"},
                                  base_url=ORIGIN, headers=self.headers)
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
        self.assertEqual(self.plan.status(), {"connected": True, "models": [{"slug":"one","name":"One"}]})
        self.plan._save(dict(self.plan._read(), expires=0))
        self.plan.models()
        self.assertEqual(self.plan._read()["refresh_token"], "rotated")
        self.assertTrue(self.plan.sign_out())
        self.assertNotIn("opaque", self.plan.path.read_text())
        self.assertEqual(self.finish(self.start()), "chatgpt-connected")
        self.assertEqual(self.args["ext_agent_host_id"], host)
        self.assertEqual(self.args["client_id"], ["issued"])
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
        self.assertEqual(self.finish(self.start()), "chatgpt-error")
        self.assertFalse(self.plan.status()["connected"])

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

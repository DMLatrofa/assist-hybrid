"""ChatGPT plan access for one self-hosted installation. No API key fallback."""
from __future__ import annotations

import base64
from contextlib import closing, contextmanager
import hashlib
import hmac
import json
import os
from pathlib import Path
import secrets
import tempfile
import threading
import time
from urllib.parse import urlencode, urlsplit
import uuid

import httpx
import jwt

from providers import LUNA_MODEL, OpenAIProvider, ProviderError

AUTH = "https://auth.openai.com"
API = "https://api.openai.com/v1"
TOKEN = AUTH + "/api/accounts/oauth/token"
NEW = "dynamic_agent_client"
SCOPE = "openid profile email offline_access resource.invoke chatgpt.tokens.use.direct"
PLAN_SCOPES = {"resource.invoke", "chatgpt.tokens.use.direct"}
INVALID_REFRESH = {"invalid_grant", "invalid_refresh_token", "token_expired",
                   "refresh_token_expired", "refresh_token_invalidated", "refresh_token_reused"}
USAGE_LIMIT = "subscription_sharing_usage_limit_exceeded"
USAGE_URL = "https://chatgpt.com/settings/usage"
LIMIT = 2 ** 20


class _SessionChanged(Exception):
    pass


class _UpstreamError(ProviderError):
    def __init__(self, response, body):
        body = body if isinstance(body, dict) else {}
        error = body.get("error")
        if isinstance(error, str):
            code, param = error, None
        else:
            fields = error if isinstance(error, dict) else body
            code, param = fields.get("code"), fields.get("param")
        self.code = code if isinstance(code, str) else None
        self.param = param if isinstance(param, str) else None
        self.status = response.status_code
        self.invalid_token = self.status == 401 and self.code == "invalid_token"
        self.refusal = None
        self.request_id = response.headers.get("x-request-id")
        self.body_shape = tuple(k for k in ("error", "detail", "code") if k in body)
        super().__init__(f"ChatGPT request failed (HTTP {self.status}).")


def _check(condition):
    if not condition:
        raise ProviderError("Invalid ChatGPT response or session")


def _client(timeout=10):
    return httpx.Client(timeout=timeout, trust_env=False, follow_redirects=False)


def _read_json(response):
    data = bytearray()
    for chunk in response.iter_bytes():
        _check(len(data) + len(chunk) <= LIMIT)
        data.extend(chunk)
    return json.loads(data)


def _http_error(response):
    try:
        body = _read_json(response)
    except (ValueError, ProviderError):
        body = None
    return _UpstreamError(response, body)


def _json(client, url, *, form=None, token=None):
    headers = {"Authorization": "Bearer " + token} if token else {}
    with client.stream("POST" if form else "GET", url, data=form, headers=headers) as response:
        if response.status_code != 200:
            raise _http_error(response)
        result = _read_json(response)
        _check(isinstance(result, dict))
        return result


def _identity(client, token, client_id, nonce):
    keys = _json(client, AUTH + "/.well-known/jwks.json")["keys"]
    kid = jwt.get_unverified_header(token)["kid"]
    matches = [k for k in keys if k.get("kid") == kid and k.get("kty") == "RSA"
               and k.get("use", "sig") == "sig" and k.get("alg", "RS256") == "RS256"]
    _check(len(matches) == 1)
    claims = jwt.decode(token, jwt.PyJWK.from_dict(matches[0]).key, algorithms=["RS256"],
                        issuer=AUTH, audience=client_id,
                        options={"require": ["exp", "sub", "iss", "aud", "nonce"]})
    _check(claims["sub"] and hmac.compare_digest(claims["nonce"], nonce)
           and claims.get("azp", client_id) == client_id)
    return claims["sub"]


def _scopes(tokens, previous=()):
    if "scope" not in tokens:
        return previous
    _check(isinstance(tokens["scope"], str))
    return tokens["scope"].split()


def _credentials(tokens, scopes, old=None):
    _check(tokens.get("token_type", "").lower() == "bearer")
    refresh = tokens.get("refresh_token", (old or {}).get("refresh_token"))
    access, ttl = tokens["access_token"], tokens["expires_in"]
    _check(type(ttl) is int and ttl > 0 and all(isinstance(s, str) and s for s in (refresh, access)))
    return dict(access_token=access, refresh_token=refresh, scopes=scopes, expires=time.time()+ttl)


def responses_payload(payload):
    messages = payload["messages"]
    items = []
    for msg in messages[1:]:
        if msg["role"] == "tool":
            items.append(dict(type="function_call_output", call_id=msg["tool_call_id"],
                              output=msg["content"]))
        elif msg.get("tool_calls"):
            for call in msg["tool_calls"]:
                items.append(dict(type="function_call", namespace="home", call_id=call["id"],
                                  name=call["function"]["name"], arguments=call["function"]["arguments"]))
        else:
            items.append(msg)
    body = dict(model=payload["model"], stream=True, store=False,
                instructions=messages[0]["content"], input=items)
    if body["model"] == LUNA_MODEL:
        body["reasoning"] = {"effort": "low"}
    if payload.get("tools"):
        functions = [dict(t["function"], type="function", strict=False) for t in payload["tools"]]
        body["tools"] = [dict(type="namespace", name="home", description="Home Assistant actions",
                              tools=functions)]
    return body


def _reply(text, calls=None, *, terminal=False):
    message = {"content": text, "tool_calls": calls or []}
    if terminal:
        message["terminal"] = True
    return {"choices": [{"message": message}]}


def _declined(text=None):
    text = text.strip() if isinstance(text, str) else ""
    return _reply(text or "ChatGPT declined this request.", terminal=True)


def _refusal(output):
    for item in output:
        if item.get("type") == "message":
            for part in item.get("content", []):
                if part.get("type") == "refusal":
                    return _declined(part.get("refusal"))


def _completed(response, allowed):
    _check(response["status"] == "completed" and isinstance(response["output"], list))
    if refusal := _refusal(response["output"]):
        return refusal
    text, calls = [], []
    for item in response["output"]:
        kind = item["type"]
        if kind == "reasoning":
            continue
        _check(item.get("status", "completed") == "completed")
        if kind == "message":
            for part in item["content"]:
                _check(part["type"] == "output_text")
                text.append(part["text"])
        elif kind == "function_call":
            _check(item.get("namespace") == "home" and item["name"] in allowed
                   and isinstance(item["arguments"], str))
            _check(isinstance(item.get("call_id"), str) and item["call_id"])
            calls.append({"id": item["call_id"], "type": "function",
                          "function": {"name": item["name"], "arguments": item["arguments"]}})
        else:
            raise ProviderError("Unexpected ChatGPT output")
    _check(text or calls)
    return _reply("".join(text), calls)


def _events(response, deadline):
    total = 0
    buffer = bytearray()
    for chunk in response.iter_bytes():
        total += len(chunk)
        _check(total <= LIMIT and time.monotonic() < deadline)
        buffer.extend(chunk)
        while b"\n" in buffer:
            line, _, buffer = buffer.partition(b"\n")
            if not line.startswith(b"data:"):
                continue
            yield json.loads(line[5:])


def _stream(response, allowed, deadline):
    if response.status_code != 200:
        raise _http_error(response)
    refusal = None
    try:
        for event in _events(response, deadline):
            kind = event["type"]
            if kind == "response.refusal.done":
                refusal = _declined(event.get("refusal"))
            if kind == "response.refusal.delta":
                refusal = refusal or _declined()
            if kind in ("response.content_part.added", "response.content_part.done"):
                part = event["part"]
                if part["type"] == "refusal":
                    refusal = _declined(part.get("refusal"))
            if kind == "response.output_item.done" and (reply := _refusal([event["item"]])):
                refusal = reply
            if kind == "error":
                raise _UpstreamError(response, event)
            if kind in ("response.failed", "response.incomplete"):
                refusal = _refusal(event["response"].get("output", [])) or refusal
                if kind == "response.failed":
                    raise _UpstreamError(response, event["response"])
                if refusal:
                    return refusal
                details = event["response"].get("incomplete_details")
                if isinstance(details, dict) and details.get("reason") == "content_filter":
                    return _declined()
                raise ProviderError("Incomplete ChatGPT response")
            if kind == "response.completed":
                if refusal:
                    return _refusal(event["response"]["output"]) or refusal
                return _completed(event["response"], allowed)
        raise ProviderError("Incomplete ChatGPT stream")
    except _UpstreamError as error:
        # A refusal and a plan usage limit can arrive in the same stream.
        error.refusal = refusal
        raise
    except (ProviderError, httpx.HTTPError, OSError, AttributeError, KeyError, TypeError, ValueError):
        # A partial refusal must never become permission to try another provider.
        if refusal:
            return refusal
        raise


class ChatGPTPlan:
    """One writer for rotating tokens shared by chat, tools and dashboard tests."""
    def __init__(self, directory):
        self.path = Path(directory) / "chatgpt-session.json"
        self.lock = threading.Lock()
        self.pending = None
        self.session_ended = threading.Event()

    def _read(self):
        if not self.path.exists():
            return {}
        _check(not self.path.is_symlink() and not self.path.stat().st_mode & 0o077)
        record = json.loads(self.path.read_text())
        _check(isinstance(record, dict))
        return record

    def _save(self, record):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(mode="w", dir=self.path.parent, delete=False) as out:
            try:
                json.dump(record, out)
                out.flush()
                os.fsync(out.fileno())
                os.replace(out.name, self.path)
            finally:
                Path(out.name).unlink(missing_ok=True)

    def status(self):
        with self.lock:
            record = self._read()
            connected = bool(record.get("access_token") and record.get("refresh_token")
                             and PLAN_SCOPES.issubset(record.get("scopes", ())))
            return dict(connected=connected, models=record.get("models", []),
                        state=record.get("state", "connected" if connected else "signed-out"))

    def resume(self):
        with self.lock:
            record = self._read()
            if record.get("state") == "usage-limit":
                del record["state"]
                self._save(record)

    def start(self, callback, binding, *, reconsent=False):
        with self.lock:
            record = self._read()
            if not record:
                record = {"ext_agent_host_id": uuid.uuid4().urn}
                self._save(record)
            state, nonce, verifier = (secrets.token_urlsafe(48) for _ in range(3))
            self.pending = (time.monotonic()+300, state, nonce, verifier, callback, binding)
            params = dict(client_id=record.get("client_id", NEW), ext_agent_host_id=record["ext_agent_host_id"],
                          redirect_uri=callback, response_type="code", scope=SCOPE, resource=API,
                          state=state, nonce=nonce, code_challenge_method="S256",
                          code_challenge=base64.urlsafe_b64encode(
                              hashlib.sha256(verifier.encode()).digest()).decode().rstrip("="))
            if params["client_id"] == NEW:
                params["agent_name_hint"] = "Assist Hybrid"
            elif reconsent:
                params["prompt"] = "consent"
            return AUTH + "/api/accounts/authorize?" + urlencode(params)

    def finish(self, query, callback, binding):
        with self.lock:
            _check(self.pending)
            deadline, state, nonce, verifier, uri, cookie = self.pending
            _check(time.monotonic() < deadline and uri == callback and hmac.compare_digest(binding, cookie)
                   and hmac.compare_digest(state, query.get("state", "")))
            self.pending = None
            record = self._read()
            cid = query.get("client_id", record.get("client_id"))
            _check(not query.get("error") and query.get("code") and cid and cid != NEW
                   and record.get("client_id", cid) == cid)
            with _client() as client:
                tokens = _json(client, TOKEN, form=dict(grant_type="authorization_code", client_id=cid,
                               code=query["code"], code_verifier=verifier, redirect_uri=uri, resource=API))
                sub = _identity(client, tokens["id_token"], cid, nonce)
                _check(record.get("subject", sub) == sub)
                scopes = _scopes(tokens)
                first = "client_id" not in record
                updated = dict(client_id=cid, subject=sub, ext_agent_host_id=record["ext_agent_host_id"])
                if PLAN_SCOPES.issubset(scopes):
                    updated.update(_credentials(tokens, scopes), models=[])
                    if record.get("state") == "usage-limit":
                        updated["state"] = "usage-limit"
                    outcome = "welcome" if first else "connected"
                else:
                    updated["state"] = outcome = "consent-required"
                self._replace_session(updated)
                return outcome

    def _replace_session(self, record):
        self._save(record)
        self.session_ended.set()
        self.session_ended = threading.Event()

    def _clear_credentials(self, record, state=None):
        registration = {k: record[k] for k in ("client_id", "subject", "ext_agent_host_id") if k in record}
        if state is not None:
            registration["state"] = state
        self._replace_session(registration)

    def sign_out(self):
        with self.lock:
            self.pending = None
            record = self._read()
            if record:
                self._clear_credentials(record)
            if not record.get("refresh_token"):
                # Reduced consent may leave a registration without a token to revoke.
                return False
            try:
                with _client() as client:
                    url = _json(client, AUTH + "/.well-known/openid-configuration")["revocation_endpoint"]
                    _check(urlsplit(url).netloc == "auth.openai.com" and url.startswith(AUTH + "/"))
                    form = dict(client_id=record["client_id"], token=record["refresh_token"],
                                token_type_hint="refresh_token")
                    for _ in range(2):
                        try:
                            result = client.post(url, data=form)
                            if result.status_code < 500:
                                return result.status_code == 200
                        except httpx.TransportError:
                            continue
            except (ValueError, KeyError, httpx.HTTPError, ProviderError):
                pass
            return False

    def _access(self, client):
        record = self._read()
        self._check_usage(record)
        if not record.get("refresh_token"):
            raise ProviderError("Sign in to ChatGPT to use your plan.")
        _check(PLAN_SCOPES.issubset(record["scopes"]))
        if record["expires"] < time.time()+60:
            try:
                tokens = _json(client, TOKEN, form=dict(grant_type="refresh_token",
                               client_id=record["client_id"], resource=API, refresh_token=record["refresh_token"]))
            except _UpstreamError as error:
                if error.code in INVALID_REFRESH:
                    self._clear_credentials(record, "sign-in-required")
                raise
            scopes = _scopes(tokens, record["scopes"])
            if not PLAN_SCOPES.issubset(scopes):
                self._clear_credentials(record, "consent-required")
                raise ProviderError("Enable ChatGPT plan usage in Settings.")
            record.update(_credentials(tokens, scopes, record))
            self._save(record)
        return record

    @staticmethod
    def _check_usage(record):
        if record.get("state") == "usage-limit":
            raise ProviderError(f"ChatGPT plan usage is paused. Review usage at {USAGE_URL}.")

    def _api_error(self, error, record, access_token):
        """Apply API failures under the session lock, without replaying a request."""
        if error.code == USAGE_LIMIT:
            record["state"] = "usage-limit"
            self._save(record)
        elif error.invalid_token and record["access_token"] == access_token:
            # A concurrent refresh may already have rotated the rejected token.
            self._clear_credentials(record, "sign-in-required")

    def models(self):
        with self.lock, _client() as client:
            record = self._access(client)
            try:
                result = _json(client, API + "/models", token=record["access_token"])
            except _UpstreamError as error:
                self._api_error(error, record, record["access_token"])
                raise
            rows = [{"slug": m["slug"], "name": m["display_name"]} for m in result["models"]
                    if m.get("visibility") == "list" and m.get("slug") and m.get("display_name")]
            _check(rows)
            record["models"] = rows
            self._save(record)
            return rows

    @contextmanager
    def _request_lock(self, deadline):
        if not self.lock.acquire(timeout=max(0, deadline - time.monotonic())):
            raise ProviderError("ChatGPT sign-in busy")
        try:
            _check(time.monotonic() < deadline)
            yield
        finally:
            self.lock.release()

    @staticmethod
    def _check_session(session_ended):
        if session_ended.is_set():
            raise _SessionChanged

    def _send(self, client, payload, record, deadline, session_ended):
        body = responses_payload(payload)
        if body["model"] == "auto":
            body["model"] = record["models"][0]["slug"]
        request = client.build_request("POST", API + "/responses",
                                       headers={"Accept": "text/event-stream"}, json=body)
        with self._request_lock(deadline):
            self._check_session(session_ended)
            current = self._read()
            self._check_usage(current)
            request.headers["Authorization"] = "Bearer " + current["access_token"]
            # Admit the request before sign-out can clear this session.
            # The lock is released as soon as the response headers arrive.
            return client.send(request, stream=True), current["access_token"]

    def _respond(self, client, payload, record, deadline, session_ended):
        try:
            try:
                response, token = self._send(client, payload, record, deadline, session_ended)
                with closing(response):
                    allowed = {t["function"]["name"] for t in payload.get("tools", [])}
                    return _stream(response, allowed, deadline)
            finally:
                self._check_session(session_ended)
        except _UpstreamError as error:
            if error.code == USAGE_LIMIT or error.invalid_token:
                # A known account transition must survive expiry of the request deadline.
                with self.lock:
                    self._check_session(session_ended)
                    try:
                        self._api_error(error, self._read(), token)
                    except (ProviderError, OSError, ValueError):
                        if not error.refusal:
                            raise
            if error.refusal:
                return error.refusal
            if error.code == "content_filter":
                return _declined()
            raise

    def transport(self, profile, payload):
        try:
            deadline = time.monotonic()+profile.timeout
            with _client(profile.timeout) as client:
                with self._request_lock(deadline):
                    record = self._access(client)
                    session_ended = self.session_ended
                return self._respond(client, payload, record, deadline, session_ended)
        except _SessionChanged:
            return _reply("The ChatGPT session changed. Please try again.", terminal=True)
        except (httpx.HTTPError, OSError, AttributeError, IndexError, KeyError, TypeError, ValueError):
            raise ProviderError("ChatGPT unavailable. Check sign-in and usage.") from None

    def provider(self, profile):
        if profile.kind == "chatgpt":
            return OpenAIProvider(profile, self.transport)
        return OpenAIProvider(profile)

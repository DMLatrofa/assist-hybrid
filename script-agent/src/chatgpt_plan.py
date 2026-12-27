"""ChatGPT plan access for one self-hosted installation. No API key fallback."""
from __future__ import annotations

import base64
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

from providers import OpenAIProvider, ProviderError

AUTH = "https://auth.openai.com"
API = "https://api.openai.com/v1"
TOKEN = AUTH + "/api/accounts/oauth/token"
NEW = "dynamic_agent_client"
SCOPE = "openid profile email offline_access resource.invoke chatgpt.tokens.use.direct"
LIMIT = 2 ** 20


def _check(condition):
    if not condition:
        raise ProviderError("Invalid ChatGPT response or session")


def _client(timeout=10):
    return httpx.Client(timeout=timeout, trust_env=False, follow_redirects=False)


def _json(client, url, *, form=None, token=None):
    headers = {"Authorization": "Bearer " + token} if token else {}
    with client.stream("POST" if form else "GET", url, data=form, headers=headers) as response:
        _check(response.status_code == 200)
        data = bytearray()
        for chunk in response.iter_bytes():
            data.extend(chunk)
            _check(len(data) <= LIMIT)
        result = json.loads(data)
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


def _credentials(tokens, old=None):
    scopes = tokens["scope"].split() if "scope" in tokens else (old or {}).get("scopes", [])
    _check({"resource.invoke", "chatgpt.tokens.use.direct"}.issubset(scopes))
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
    if payload.get("tools"):
        functions = [dict(t["function"], type="function", strict=False) for t in payload["tools"]]
        body["tools"] = [dict(type="namespace", name="home", description="Home Assistant actions",
                              tools=functions)]
    return body


def _completed(response, allowed):
    _check(response["status"] == "completed" and isinstance(response["output"], list))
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
    return {"choices": [{"message": {"content": "".join(text), "tool_calls": calls}}]}


def _stream(response, allowed, deadline):
    _check(response.status_code == 200)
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
            event = json.loads(line[5:])
            if event["type"] in ("response.failed", "response.incomplete", "error"):
                raise ProviderError("ChatGPT request failed. Check plan access and usage.")
            if event["type"] == "response.completed":
                return _completed(event["response"], allowed)
    raise ProviderError("Incomplete ChatGPT stream")


class ChatGPTPlan:
    """One writer for rotating tokens shared by chat, tools and dashboard tests."""
    def __init__(self, directory):
        self.path = Path(directory) / "chatgpt-session.json"
        self.lock = threading.Lock()
        self.pending = None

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
            return dict(connected=bool(record.get("access_token")), models=record.get("models", []))

    def start(self, callback, binding):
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
                values = _credentials(tokens)
                first = "client_id" not in record
                record.update(values, client_id=cid, subject=sub, models=[])
                self._save(record)
                return first

    def sign_out(self):
        with self.lock:
            self.pending = None
            record = self._read()
            if not record.get("refresh_token"):
                return True
            self._save({k: record[k] for k in ("client_id", "subject", "ext_agent_host_id")})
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
        _check(record.get("refresh_token") and "chatgpt.tokens.use.direct" in record["scopes"])
        if record["expires"] < time.time()+60:
            tokens = _json(client, TOKEN, form=dict(grant_type="refresh_token",
                           client_id=record["client_id"], resource=API, refresh_token=record["refresh_token"]))
            record.update(_credentials(tokens, record))
            self._save(record)
        return record

    def models(self):
        with self.lock, _client() as client:
            record = self._access(client)
            result = _json(client, API + "/models", token=record["access_token"])
            rows = [{"slug": m["slug"], "name": m["display_name"]} for m in result["models"]
                    if m.get("visibility") == "list" and m.get("slug") and m.get("display_name")]
            _check(rows)
            record["models"] = rows
            self._save(record)
            return rows

    def transport(self, profile, payload):
        try:
            deadline = time.monotonic()+profile.timeout
            with _client(profile.timeout) as client:
                if not self.lock.acquire(timeout=profile.timeout):
                    raise ProviderError("ChatGPT sign-in busy")
                try:
                    record = self._access(client)
                finally:
                    self.lock.release()
                _check(time.monotonic() < deadline)
                body = responses_payload(payload)
                if body["model"] == "auto":
                    body["model"] = record["models"][0]["slug"]
                allowed = {t["function"]["name"] for t in payload.get("tools", [])}
                headers = {"Authorization": "Bearer " + record["access_token"], "Accept": "text/event-stream"}
                with client.stream("POST", API + "/responses", headers=headers, json=body) as response:
                    return _stream(response, allowed, deadline)
        except (httpx.HTTPError, OSError, AttributeError, IndexError, KeyError, TypeError, ValueError):
            raise ProviderError("ChatGPT unavailable. Check sign-in and usage.") from None

    def provider(self, profile):
        if profile.kind == "chatgpt":
            return OpenAIProvider(profile, self.transport)
        return OpenAIProvider(profile)

"""Bounded provider adapters. Network access occurs only on an explicit request."""
from __future__ import annotations

import asyncio
import contextvars
import hashlib
import ipaddress
import socket
from concurrent.futures import ThreadPoolExecutor

import aiohttp
import json
import logging
import os
import re
import tempfile
import threading
import urllib.error
import urllib.parse
import urllib.request
from diagnostics import measure
from stt import SttConfig
from turn_context import chat_text
from dataclasses import dataclass, field, asdict, replace
from pathlib import Path
from typing import Any, Protocol


LUNA_MODEL = "gpt-6-luna"
DEFAULT_CHATGPT_CATALOG_MODE = "fallback"
_SECRETS = set()
_STT_HOSTS = {"stt_openai": "https://api.openai.com/v1", "stt_deepseek": "https://api.deepseek.com/v1"}
_DEEPSEEK_CHAT = {"https://api.deepseek.com", "https://api.deepseek.com/v1"}


def redact_content(value):
    return _redact(value)


def protect_secrets(values):
    """Keep deployment credentials out of outbound model requests."""
    _SECRETS.update(v for v in values if isinstance(v, str) and v.strip())


def _redact(value, extra=""):
    if isinstance(value, str):
        for secret in sorted(_SECRETS | ({extra} if extra and extra.strip() else set()), key=len, reverse=True):
            value = value.replace(secret, "[redacted]")
        return value
    if isinstance(value, list):
        return [_redact(v, extra) for v in value]
    if isinstance(value, dict):
        return {_redact(k, extra): _redact(v, extra) for k, v in value.items()}
    return value


class CredentialFormatter(logging.Formatter):
    """Mask configured credentials even inside exception messages."""

    def format(self, record):
        return _redact(super().format(record))


def load_provider_credentials():
    """An optional deployment file separates all provider keys from settings."""
    filename = os.environ.get("SCRIPT_AGENT_PROVIDER_SECRETS_FILE")
    if not filename:
        return None
    try:
        with Path(filename).open(encoding="utf-8") as source:
            data = source.read(32769)
        credentials = json.loads(data)
        if len(data) > 32768 or not isinstance(credentials, dict):
            raise ValueError()
        for role, entry in credentials.items():
            if role not in ("tools", "chat", "chat_fallback", "stt_primary", "stt_fallback", *_STT_HOSTS):
                raise ValueError()
            if not isinstance(entry, dict) or set(entry) != {"endpoint", "api_key"}:
                raise ValueError()
            if role in _STT_HOSTS and entry["endpoint"] != _STT_HOSTS[role]:
                raise ValueError()
            if not all(isinstance(value, str) and 0 < len(value) <= 2048
                       and not any(char in value for char in "\r\n\0") for value in entry.values()):
                raise ValueError()
        protect_secrets(entry["api_key"] for entry in credentials.values())
    except (OSError, ValueError):
        raise ValueError("Invalid SCRIPT_AGENT_PROVIDER_SECRETS_FILE") from None
    return credentials


class ProviderError(Exception):
    """A provider failed. Messages never contain remote bodies or credentials."""


class ToolProvider(Protocol):
    def get_tool_calls_with_history(self, text: str, language: str, history: list) -> tuple: ...


class ChatProvider(Protocol):
    def chat(self, text: str, history: list) -> str: ...


_LAN = tuple(ipaddress.ip_network(net) for net in
             ("127.0.0.0/8", "10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16",
              "::1/128", "fc00::/7"))


def _is_lan(host):
    try:
        address = ipaddress.ip_address(host.split("%", 1)[0])
        if isinstance(address, ipaddress.IPv6Address) and address.ipv4_mapped:
            address = address.ipv4_mapped
        return any(address.version == net.version and address in net for net in _LAN)
    except ValueError:
        return False


def endpoint_url(value: str, kind: str) -> str:
    p = urllib.parse.urlsplit(value)
    if not p.hostname or p.username or p.password or p.query or p.fragment:
        raise ValueError("Invalid endpoint")
    try:
        address = ipaddress.ip_address(p.hostname)
    except ValueError:
        address = None
    loopback = bool(address and address.is_loopback) or p.hostname == "localhost"
    if kind == "local":
        if address:
            if not _is_lan(p.hostname):
                raise ValueError("Local provider requires a local address")
        elif not (p.hostname == "localhost" or p.hostname.endswith(".local")
                  or "." not in p.hostname):
            raise ValueError("Local provider requires a local address")
    if p.scheme != "https" and not (p.scheme == "http" and (kind == "local" or loopback)):
        raise ValueError("HTTPS required for external endpoints")
    return value.rstrip("/")


@dataclass(frozen=True)
class Profile:
    kind: str = "none"
    model: str = ""
    endpoint: str = ""
    timeout: int = 30
    api_key: str = field(default="", repr=False)

    @classmethod
    def parse(cls, raw: dict, role: str):
        if not isinstance(raw, dict):
            raise ValueError("Invalid profile")
        kind = raw.get("kind", "none")
        allowed = ("gemma", "api", "local") if role == "tools" else ("none", "api", "local")
        if kind not in (*allowed, "chatgpt"):
            raise ValueError("Invalid provider kind")
        model = raw.get("model", "")
        endpoint = raw.get("endpoint", "")
        key = raw.get("api_key", "")
        timeout = raw.get("timeout", 30)
        if not all(isinstance(v, str) and len(v) <= 2048 for v in (model, endpoint, key)):
            raise ValueError("Invalid provider fields")
        if type(timeout) is not int or not 1 <= timeout <= 120:
            raise ValueError("Timeout must be between 1 and 120 seconds")
        if kind == "chatgpt":
            if endpoint or key or not model.strip():
                raise ValueError("ChatGPT uses plan sign-in and a model only")
        if kind in ("api", "local"):
            if not model.strip():
                raise ValueError("Model required")
            endpoint = endpoint_url(endpoint, kind)
        if kind == "gemma" and role != "tools":
            raise ValueError("Invalid provider")
        return cls(kind, model, endpoint, timeout, key)

    def public(self):
        return {"kind": self.kind, "model": self.model, "endpoint": self.endpoint,
                "timeout": self.timeout, "has_key": bool(self.api_key)}


@dataclass(frozen=True)
class ProviderConfig:
    mode: str = "local"
    tools: Profile = field(default_factory=lambda: Profile(kind="gemma"))
    chat: Profile = field(default_factory=Profile)
    chat_fallback: Profile | None = None
    stt: SttConfig = field(default_factory=SttConfig)
    deepseek_home_context: bool = False
    extended_history: bool = False
    catalog_mode: str = "standard"

    @classmethod
    def parse(cls, raw):
        if not isinstance(raw, dict):
            raise ValueError("Invalid configuration")
        mode = raw.get("mode", "local")
        if mode not in ("local", "hybrid", "api"):
            raise ValueError("Invalid mode")
        tools = Profile.parse(raw.get("tools", {"kind": "gemma"}), "tools")
        chat = Profile.parse(raw.get("chat", {}), "chat")
        fallback = Profile.parse(raw["chat_fallback"], "chat") if raw.get("chat_fallback") else None
        if fallback and fallback.kind == "none":
            fallback = None
        if fallback and chat.kind == "none":
            raise ValueError("Chat fallback requires a primary chat provider")
        if tools.kind == "none":
            raise ValueError("Tool provider required")
        if mode == "local" and any(p and p.kind in ("api", "chatgpt") for p in (tools, chat, fallback)):
            raise ValueError("Local mode cannot use API providers")
        if mode == "api" and any(p and p.kind not in ("api", "chatgpt")
                                 for p in (tools, chat, fallback)):
            raise ValueError("API mode requires API providers")
        # Older provider files can lack a catalog policy. Loading them must keep Standard.
        catalog_mode = raw.get("catalog_mode", "standard")
        if catalog_mode not in ("standard", "fallback", "always"):
            raise ValueError("Invalid catalog mode")
        if catalog_mode != "standard" and tools.kind != "chatgpt":
            raise ValueError("Catalog routing requires the ChatGPT tool provider")
        stt = raw.get("stt", {})
        if not isinstance(stt, dict):
            raise ValueError("Invalid STT configuration")
        speech = SttConfig.parse(mode, stt.get("primary"), stt.get("fallback"))
        share = raw.get("deepseek_home_context", False)
        extended = raw.get("extended_history", False)
        if type(share) is not bool or type(extended) is not bool:
            raise ValueError("Invalid history settings")
        if share and (chat.kind != "api" or chat.endpoint not in _DEEPSEEK_CHAT):
            raise ValueError("Home summaries require the selected DeepSeek chat endpoint")
        return cls(mode, tools, chat, fallback, speech, share, extended, catalog_mode)

    def public(self):
        return {"mode": self.mode, "tools": self.tools.public(), "chat": self.chat.public(),
                "chat_fallback": self.chat_fallback.public() if self.chat_fallback else None,
                "stt": self.stt.public(), "deepseek_home_context": self.deepseek_home_context,
                "extended_history": self.extended_history, "catalog_mode": self.catalog_mode}

    def with_file_credentials(self, credentials):
        if credentials is None:
            return self

        def apply(role, profile):
            if profile is None:
                return None
            entry = credentials.get(role, {})
            key = ""
            if (profile.kind in ("api", "local") and entry
                    and entry["endpoint"].rstrip("/") == profile.endpoint):
                key = entry["api_key"]
            elif role in ("stt_primary", "stt_fallback") and profile.kind == "api":
                slot = "stt_" + profile.protocol
                entry = credentials.get(slot)
                if entry and profile.endpoint == _STT_HOSTS.get(slot) == entry["endpoint"]:
                    key = entry["api_key"]
            return replace(profile, api_key=key)

        return replace(
            self,
            tools=apply("tools", self.tools),
            chat=apply("chat", self.chat),
            chat_fallback=apply("chat_fallback", self.chat_fallback),
            stt=replace(self.stt, primary=apply("stt_primary", self.stt.primary),
                        fallback=apply("stt_fallback", self.stt.fallback)),
        )

    def credentials(self):
        return [profile.api_key for profile in (self.tools, self.chat, self.chat_fallback,
                                                self.stt.primary, self.stt.fallback) if profile]

    def save(self, path: Path):
        body = json.dumps(asdict(self))
        if len(body) > 16384:
            raise ValueError("Provider configuration too large")
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".providers-")
        try:
            with os.fdopen(fd, "w") as f:
                f.write(body)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp, path)
        finally:
            if os.path.exists(tmp):
                os.unlink(tmp)

    @classmethod
    def load(cls, path: Path):
        if not path.exists():
            return cls()
        with path.open() as f:
            data = f.read(16385)
        if len(data) > 16384:
            raise ValueError("Provider configuration too large")
        return cls.parse(json.loads(data))


def wyoming_request_id(value):
    """Keep installer IDs and give custom setup requests a stable, private marker."""
    if not isinstance(value, str) or not value:
        raise ValueError("Invalid Wyoming setup marker")
    if re.fullmatch(r"[0-9a-f]{32}", value):
        return value
    return hashlib.sha256(value.encode()).hexdigest()[:32]


def initial_providers():
    """Only for a new deployment, before any provider settings exist."""
    if os.getenv("HYBRID_START_CHATGPT") == "true":
        profile = {"kind": "chatgpt", "model": LUNA_MODEL}
        return {"mode": "hybrid", "tools": profile.copy(), "chat": profile.copy(),
                "catalog_mode": DEFAULT_CHATGPT_CATALOG_MODE}
    return {"mode": "local", "tools": {"kind": "gemma"}, "extended_history": True}


# Only explicit informational questions can leave the action path. Unknown
# utterances, references, and any home-control vocabulary stay on the tool path.
_CONTROL = re.compile(r"\b(?:accend\w*|speg\w*|spegn\w*|luc\w*|lamp\w*|"
                      r"stanz\w*|studi[oa]\w*|cucin\w*|termostat\w*|"
                      r"metti\w*|impost\w*|porta|portala|portalo|portale|portali|portami|portare|"
                      r"regola|regolala|regolalo|regolare|abbass\w*|alz\w*|"
                      r"attiv\w*|disattiv\w*|apri\w*|chiud\w*|avvi\w*|ferm\w*|"
                      r"illumin\w*|riscald\w*|dispositiv\w*|interruttor\w*|"
                      r"stato|stati|temperatur\w*|caldai\w*|ventil\w*|"
                      r"tapparell\w*|serratur\w*|climatizz\w*|"
                      r"turn|switch|light\w*|set|on|off|dimmer\w*)\b", re.I)
# Explicit information requests can cover any topic. The control vocabulary
# and the caller's alias lookup keep home requests on the validation path.
_QUESTION = re.compile(
    r"^(?:perché|perche|che cosa|cosa (?:è|sono|significa)|"
    r"chi (?:è|era|ha)|quando (?:è|fu|sarà)|quanto (?:fa|è|sono|costa|dura)|"
    r"qual(?:e| è| é| era)|come (?:funziona(?:no)?|si|mai)|"
    r"spiegami|spiega|descrivimi|raccontami|"
    r"dimmi (?:perché|perche|come|cosa|quale|quali|chi|quando|quanto)|"
    r"what (?:is|are)|why (?:is|are|does)|who (?:is|was)|how (?:many|much|does|do))"
    r"\b(?=\s+\w)", re.I)
_GENERIC = re.compile(
    r"^(?:dimmi (?:una? |un po' di )?(?:barzellett\w*|stori\w*|ricett\w*|curiosità)\b|"
    r"che tempo fa\b)", re.I)
_CHAT_FOLLOWUP = re.compile(
    r"^(?:e (?:per (?:circa )?\d{1,3} (?:persone|porzioni)|"
    r"perché|perche|come mai|quanto (?:dura|costa|tempo)|come funziona|"
    r"cosa significa|quando succede)(?:\s+[\w’'-]+)*|"
    r"puoi (?:approfondire|continuare|spiegare meglio|fare un esempio)(?:\s+[\w’'-]+)*|"
    r"approfondisci|continua|spiega meglio)[?!. ]*$", re.I)



def routing_alias_text(text: str) -> str:
    # Only the initial cooking verb is removed. A later location such as
    # "in cucina" remains available to the alias resolver.
    return re.sub(r"^come si cucina\b", "come si prepara", text, flags=re.I)


def route_request(text: str, previous_chat=False) -> str:
    text = text.strip()
    if len(text) > 500:
        return "tool"
    if _CONTROL.search(routing_alias_text(text)) or re.search(
            r"\b(?:non|funziona male|funzionano male|broken|doesn.t|device|home assistant)\b", text, re.I):
        return "tool"
    if (re.fullmatch(r"cosa (?:ho fatto|ti ho chiesto|abbiamo fatto)(?: prima| finora)?[?.!]*", text, re.I)
            or _QUESTION.search(text) or _GENERIC.search(text)
            or (previous_chat and _CHAT_FOLLOWUP.fullmatch(text))):
        return "chat"
    return "tool"


_DNS_POOL = ThreadPoolExecutor(max_workers=4, thread_name_prefix="provider-dns")
_CHAT_POOL = ThreadPoolExecutor(max_workers=3, thread_name_prefix="assistant-chat")
_CHAT_SLOTS = threading.BoundedSemaphore(3)


async def chat_reply(router, text, history):
    """Keep stalled chat requests out of the default executor used by local STT."""
    if not _CHAT_SLOTS.acquire(blocking=False):
        raise ProviderError("Chat busy")
    try:
        job = _CHAT_POOL.submit(contextvars.copy_context().run, router.chat, text, history)
    except Exception:
        _CHAT_SLOTS.release()
        raise
    job.add_done_callback(lambda _: _CHAT_SLOTS.release())
    return await asyncio.wrap_future(job)


class ProviderResolver(aiohttp.abc.AbstractResolver):
    """Resolve once and connect only to the addresses checked here."""
    def __init__(self, local):
        self.local = local

    async def resolve(self, host, port=0, family=socket.AF_INET):
        loop = asyncio.get_running_loop()
        infos = await loop.run_in_executor(_DNS_POOL, lambda: socket.getaddrinfo(
            host, port, family=family, type=socket.SOCK_STREAM))
        if not infos or (self.local and any(not _is_lan(info[4][0]) for info in infos)):
            raise OSError("Provider address is outside the local network")
        return [{"hostname": host, "host": info[4][0], "port": info[4][1],
                 "family": info[0], "proto": info[2], "flags": socket.AI_NUMERICHOST}
                for info in infos]

    async def close(self):
        pass


async def _http_request(profile, payload):
    async with asyncio.timeout(profile.timeout):
        return await _perform_http_request(profile, payload)


async def _perform_http_request(profile, payload):
    endpoint_url(profile.endpoint, profile.kind)
    headers = {"Content-Type": "application/json"}
    if profile.api_key:
        headers["Authorization"] = "Bearer " + profile.api_key
    resolver = ProviderResolver(profile.kind == "local")
    connector = aiohttp.TCPConnector(resolver=resolver, use_dns_cache=False)
    timeout = aiohttp.ClientTimeout(total=profile.timeout)
    async with aiohttp.ClientSession(connector=connector, timeout=timeout, trust_env=False) as session:
        async with session.post(profile.endpoint + "/chat/completions", json=payload,
                                headers=headers, allow_redirects=False) as response:
            if response.status < 200 or response.status >= 300:
                raise ProviderError("Provider unavailable")
            data = bytearray()
            async for chunk in response.content.iter_chunked(16384):
                data.extend(chunk)
                if len(data) > 1048576:
                    raise ProviderError("Response too large")
            return json.loads(data)


def http_transport(profile: Profile, payload: dict):
    # This synchronous adapter runs on the provider worker. DNS work uses a
    # shared bounded pool so a timed-out lookup cannot delay loop shutdown.
    loop = asyncio.new_event_loop()
    try:
        return loop.run_until_complete(_http_request(profile, payload))
    except (OSError, ValueError, TimeoutError, aiohttp.ClientError):
        raise ProviderError("Provider unavailable") from None
    finally:
        loop.close()


def bounded_history(history, *, extended=False):
    result = []
    remaining = 16000 if extended else 4000
    for turn in reversed(history if extended else history[-8:]):
        user = str(turn.get("user", ""))[:2000 if extended else 500]
        assistant = str(turn.get("assistant", ""))[:4000 if extended else 500]
        size = len(user) + len(assistant) + (32 if extended else 0)
        if size > remaining:
            break
        remaining -= size
        result[0:0] = [{"role": "user", "content": user},
                       {"role": "assistant", "content": assistant}]
    return result


class TerminalReply(str):
    """A refusal or cancelled session. Never reinterpret it as a missing command."""


class OpenAIProvider:
    def __init__(self, profile: Profile, transport=http_transport):
        self.profile, self.transport = profile, transport
        if profile.kind == "chatgpt" and transport is http_transport:
            raise ProviderError("ChatGPT requires a signed-in plan transport")
        self.tools = []
        self.extended_chat = False

    def reload(self, tools):
        self.tools = tools

    def _request(self, messages, tools=None):
        payload = {"model": self.profile.model, "messages": messages,
                   "temperature": 0, "max_tokens": 1024 if tools is None else 512}
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"
        try:
            response = self.transport(self.profile, _redact(payload, self.profile.api_key))
            choices = response.get("choices") if isinstance(response, dict) else None
            if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
                raise ProviderError("Malformed provider response")
            choice = choices[0]
            if choice.get("finish_reason") == "length":
                raise ProviderError("Incomplete response")
            message = choice["message"]
            if not isinstance(message, dict):
                raise ValueError()
            message = _redact(message, self.profile.api_key)
            if self.profile.kind == "chatgpt" and message.get("terminal") is True:
                return {"content": TerminalReply(message["content"][:4000]), "tool_calls": []}
            return message
        except (KeyError, IndexError, TypeError, ValueError):
            raise ProviderError("Malformed provider response") from None

    def chat(self, text, history, instructions=""):
        messages = [{"role": "system", "content":
                     "Rispondi nella lingua dell'utente in modo sintetico, adatto alla voce. "
                     "Non puoi eseguire azioni.\n" + instructions}]
        messages += bounded_history(history, extended=self.extended_chat)
        messages.append({"role": "user", "content": text[:2000]})
        if self.extended_chat:
            messages[0]["content"] += (
                "\nPer i comandi precedenti riporta solo gli esiti registrati. "
                "Una simulazione non invia comandi. L'accettazione non verifica lo stato fisico."
            )
        # Admin guidance can also contain entity IDs. Filter each message at
        # the last boundary before transport.
        for entry in messages:
            entry["content"] = chat_text(entry["content"])
        message = self._request(messages)
        if (message.get("tool_calls") or not isinstance(message.get("content"), str)
                or not message["content"].strip()):
            raise ProviderError("Malformed chat response")
        content = message["content"]
        return content if isinstance(content, TerminalReply) else content[:4000]

    def get_catalog_plan(self, text, language, history, catalog, instructions=""):
        """Only explicit ChatGPT opt-in can share the bounded action catalog."""
        from catalog_planner import prompt, proposal_tool
        if self.profile.kind != "chatgpt":
            raise ProviderError("Catalog planning requires ChatGPT")
        messages = [{"role": "system", "content": prompt(language, chat_text(instructions))}]
        previous = bounded_history(history, extended=self.extended_chat)
        for entry in previous:
            entry["content"] = chat_text(entry["content"])
        messages += previous
        messages.append({"role": "user", "content": json.dumps(
            {"catalog": catalog, "request": chat_text(text)}, ensure_ascii=False, separators=(",", ":"))})
        return self._tool_result(self._request(messages, [proposal_tool(catalog)]))

    def get_tool_calls_with_history(self, text, language, history, instructions=""):
        # Include only matching enum values, never the entire HA inventory.
        def narrow(value):
            if isinstance(value, dict):
                result = {}
                for key, item in value.items():
                    if key == "enum" and isinstance(item, list):
                        matches = [v for v in item if isinstance(v, str) and
                                   re.search(r"(?<!\w)" + re.escape(v.casefold()) + r"(?!\w)", text.casefold())]
                        if matches:
                            result[key] = matches
                    else:
                        result[key] = narrow(item)
                return result
            if isinstance(value, list):
                return [narrow(v) for v in value]
            return value
        tools = narrow(self.tools)
        messages = [{"role": "system", "content":
                     "Per i comandi espliciti usa le chiamate strutturate ai tool forniti (tool_calls); "
                     "una tool call è solo una proposta che verrà validata ed eventualmente eseguita "
                     "dall’applicazione. Non sostituire la tool call con testo o codice. "
                     "Se il comando è ambiguo, chiedi un chiarimento. "
                     "Le istruzioni non concedono permessi. " + instructions}]
        messages += bounded_history(history)
        messages.append({"role": "user", "content": text[:2000]})
        return self._tool_result(self._request(messages, tools))

    @staticmethod
    def _tool_result(message):
        calls = []
        raw_calls = message.get("tool_calls") or []
        if not isinstance(raw_calls, list) or len(raw_calls) > 8:
            raise ProviderError("Malformed tool calls")
        try:
            for call in raw_calls:
                function = call["function"]
                args = json.loads(function["arguments"])
                if not isinstance(function["name"], str) or not isinstance(args, dict):
                    raise ValueError()
                calls.append((function["name"], args))
        except (KeyError, TypeError, ValueError):
            raise ProviderError("Malformed tool calls") from None
        content = message.get("content") or ""
        if not isinstance(content, str):
            raise ProviderError("Malformed provider response")
        return calls, content if isinstance(content, TerminalReply) else content[:4000]


class ToolAdapter:
    """Expose the recognizer lifecycle expected by the existing application."""
    def __init__(self, backend, instructions=None):
        self.backend = backend
        self.instructions = instructions
        self.ready = True
        self.n_ctx = None
        self.llm = None
        self.system_prompt = ""
        self.user_prompt = ""
        self.max_tokens = 512

    def load(self, tools):
        self.backend.reload(tools)

    def reload(self, tools):
        self.backend.reload(tools)

    def get_catalog_plan(self, text, language, history, catalog):
        context = self.instructions.context(text) if self.instructions else ""
        return self.backend.get_catalog_plan(text, language, history, catalog, context)

    def get_tool_calls_with_history(self, text, language, history):
        context = self.instructions.context(text) if self.instructions else ""
        return self.backend.get_tool_calls_with_history(text, language, history, context)

    def describe(self):
        return {"filename": self.backend.profile.model, "repo_id": self.backend.profile.endpoint,
                "max_tokens": self.max_tokens, "n_ctx": None, "n_threads": None}

    def required_n_ctx(self, tools):
        return 0


class ChatRouter:
    def __init__(self, config, instructions=None, factory=OpenAIProvider):
        self.primary = factory(config.chat) if config.chat.kind != "none" else None
        self.fallback = factory(config.chat_fallback) if config.chat_fallback and config.chat_fallback.kind != "none" else None
        self.instructions = instructions
        self.primary_kind = config.chat.kind
        self.share_home = (config.deepseek_home_context and config.chat.kind == "api"
                           and config.chat.endpoint in _DEEPSEEK_CHAT)
        if self.share_home and isinstance(self.primary, OpenAIProvider):
            self.primary.extended_chat = True
        self.fallback_kind = config.chat_fallback.kind if config.chat_fallback else None

    def chat(self, text, history):
        context = self.instructions.context(text) if self.instructions else ""
        if self.primary is None:
            raise ProviderError("Chat unavailable")
        try:
            with measure("chat-primary", self.primary_kind):
                return self.primary.chat(text, history, context)
        except ProviderError:
            if self.fallback is None:
                raise
            with measure("chat-fallback", self.fallback_kind):
                # Even a previous chat reply could quote a household action.
                return self.fallback.chat(text, [] if self.share_home else history, context)

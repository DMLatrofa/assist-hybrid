"""Opt-in STT providers and bounded, process-local audio for clarification."""
from __future__ import annotations

import asyncio
import hmac
import io
import ipaddress
import json
import re
import secrets
import socket
import time
import urllib.parse
import wave
from collections import OrderedDict, deque
from dataclasses import dataclass, field, replace

import aiohttp
from wyoming.asr import Transcribe, Transcript
from wyoming.audio import AudioStart, AudioChunk, AudioStop
from wyoming.client import AsyncTcpClient
from wyoming.error import Error

from audio_debug import AudioDebug
from italian_stt import Disagreement, MAX_FIRST_PASS_BYTES

MAX_AUDIO = 960_000  # 30 seconds, mono 16 kHz signed 16-bit PCM
_QTSS_CREDIT = re.compile(
    r"sottotitoli(?:\s+e\s+revisione)?\s+a\s+cura\s+di\s+"
    r"(?:qtss|q\.\s*t\.\s*s\.\s*s)[\s.!?,;:…]*",
    re.IGNORECASE,
)
_ELLIPSIS_ONLY = re.compile(r"[.\s…]+")


@dataclass(frozen=True)
class AudioFormat:
    rate: int = 16000
    width: int = 2
    channels: int = 1

    def valid(self):
        return (self.rate, self.width, self.channels) == (16000, 2, 1)


@dataclass
class AudioRecord:
    audio: bytes
    format: AudioFormat
    expires: float
    token: str = field(repr=False)
    session: str | None = None
    expected_session: str | None = None
    provider: str = ""
    latency_ms: int = 0
    revision: int | None = None
    disagreement: Disagreement | None = field(default=None, repr=False)
    vosk_text: str | None = field(default=None, repr=False)
    vosk_conflict: bool = False
    language: str = ""


class AudioVault:
    """Single-use unbound references become bound to exactly one conversation."""
    def __init__(self, ttl=90, max_bytes=32 * 1024 * 1024, max_items=256,
                 clock=time.monotonic):
        if ttl <= 0 or max_bytes < 1 or max_items < 1:
            raise ValueError("Invalid audio limits")
        self.ttl, self.max_bytes, self.max_items, self.clock = ttl, max_bytes, max_items, clock
        self.records = OrderedDict()
        self.size = 0

    def _remove(self, key):
        record = self.records.pop(key, None)
        if record:
            self.size -= len(record.audio)

    def expire(self):
        for key, record in list(self.records.items()):
            if record.expires <= self.clock():
                self._remove(key)

    def put(self, turn, token, audio, fmt, expected_session=None, *, retain=True):
        self.expire()
        if (not valid_ref(turn) or not valid_ref(token) or not fmt.valid() or
                not audio or len(audio) > min(MAX_AUDIO, self.max_bytes) or len(audio) % 2):
            raise ValueError("Invalid audio")
        if turn in self.records:
            raise ValueError("Duplicate audio reference")
        if not retain:
            audio = b""
        while self.records and (self.size + len(audio) > self.max_bytes or
                                len(self.records) >= self.max_items):
            self._remove(next(iter(self.records)))
        record = AudioRecord(bytes(audio), fmt, self.clock() + self.ttl, token, expected_session=expected_session)
        self.records[turn] = record
        self.size += len(audio)
        # Release even if no subsequent traffic arrives.
        try:
            asyncio.get_running_loop().call_later(self.ttl, self.expire)
        except RuntimeError:
            pass

    def bind(self, session, turn, token):
        self.expire()
        r = self.records.get(turn)
        if not (valid_session(session) and r and r.session is None and valid_ref(token)
                and (r.expected_session is None or r.expected_session == session)
                and hmac.compare_digest(r.token, token)):
            return False
        r.session = session
        r.token = ""
        return True

    def get(self, session, turn):
        self.expire()
        r = self.records.get(turn)
        return r if r and r.session == session else None

    def discard_unbound(self, session, turn, token):
        self.expire()
        if not valid_ref(turn):
            return
        r = self.records.get(turn)
        if (r and r.session is None and r.expected_session == session and valid_ref(token)
                and hmac.compare_digest(r.token, token)):
            self._remove(turn)

    def discard(self, session, *turns):
        for turn in turns:
            if self.get(session, turn):
                self._remove(turn)


def valid_session(value):
    """Match the bridge's opaque Home Assistant conversation IDs."""
    return isinstance(value, str) and 0 < len(value) <= 128


def valid_ref(value):
    return valid_session(value) and value.isascii() and all(
        c.isalnum() or c in "-_" for c in value)


@dataclass(frozen=True)
class SttProfile:
    kind: str = "none"
    endpoint: str = ""
    model: str = ""
    timeout: int = 30
    api_key: str = field(default="", repr=False)
    protocol: str = "openai"

    @classmethod
    def parse(cls, raw):
        from providers import endpoint_url
        if not isinstance(raw, dict):
            raise ValueError("Invalid STT profile")
        kind = raw.get("kind", "none")
        endpoint, model, key = (raw.get(k, "") for k in ("endpoint", "model", "api_key"))
        timeout = raw.get("timeout", 30)
        protocol = raw.get("protocol", "openai")
        if protocol not in ("openai", "deepseek"):
            raise ValueError("Invalid STT protocol")
        if kind not in ("none", "wyoming", "api") or not all(
                isinstance(v, str) and len(v) <= 2048 for v in (endpoint, model, key)):
            raise ValueError("Invalid STT fields")
        if type(timeout) is not int or not 1 <= timeout <= 120:
            raise ValueError("Invalid STT timeout")
        if kind == "wyoming":
            p = urllib.parse.urlsplit(endpoint)
            if (p.scheme != "tcp" or not p.hostname or not p.port or p.username or
                    p.password or p.path not in ("", "/") or p.query or p.fragment):
                raise ValueError("Invalid Wyoming address")
            # Apply the same local-only host validation as other local providers.
            endpoint_url("http://" + (f"[{p.hostname}]" if ":" in p.hostname else p.hostname), "local")
            key = ""
        elif kind == "api":
            if protocol == "openai" and not model.strip():
                raise ValueError("STT model required")
            endpoint = endpoint_url(endpoint, "api")
        else:
            endpoint, model, key = "", "", ""
        if kind != "api":
            protocol = "openai"
        return cls(kind, endpoint, model, timeout, key, protocol)

    @property
    def has_key(self):
        return bool(self.api_key) and self.api_key == self.api_key.strip()

    @property
    def missing_key(self):
        if self.kind != "api" or self.has_key:
            return False
        if self.api_key:  # Never send malformed credentials, even to a custom endpoint.
            return True
        host = urllib.parse.urlsplit(self.endpoint).hostname or ""
        return host.rstrip(".") in ("api.openai.com", "api.deepseek.com")

    @property
    def clarify_disagreement(self):
        return self.kind == "api" and (self.protocol == "deepseek"
                                       or self.endpoint == "https://api.openai.com/v1")

    def public(self):
        return {"kind": self.kind, "endpoint": self.endpoint, "model": self.model,
                "timeout": self.timeout, "has_key": self.has_key, "protocol": self.protocol}


@dataclass(frozen=True)
class SttConfig:
    primary: SttProfile = field(default_factory=SttProfile)
    fallback: SttProfile | None = None

    @classmethod
    def parse(cls, mode, primary, fallback=None):
        if primary is not None and not isinstance(primary, dict):
            raise ValueError("Invalid primary STT")
        if fallback is not None and not isinstance(fallback, dict):
            raise ValueError("Invalid fallback STT")
        p = SttProfile.parse(primary if primary is not None else {})
        f = SttProfile.parse(fallback) if fallback is not None else None
        if f and f.kind == "none":
            f = None
        if f and p.kind == "none":
            raise ValueError("STT fallback needs a primary")
        if mode == "local" and any(x and x.kind == "api" for x in (p, f)):
            raise ValueError("Local mode cannot use API STT")
        if mode == "api" and any(x and x.kind not in ("api", "none") for x in (p, f)):
            raise ValueError("API mode cannot use local STT")
        return cls(p, f)

    def available(self):
        # A missing fallback must not retain audio or displace local Wyoming
        # on disagreement. Never promote another engine to primary.
        if self.fallback and self.fallback.missing_key:
            return replace(self, fallback=None)
        return self

    def public(self):
        return {"primary": self.primary.public(),
                "fallback": self.fallback.public() if self.fallback else None}


def api_transcription_url(profile):
    """Build the selected API route from a base URL or a full DeepSeek URL."""
    base = profile.endpoint.rstrip("/")
    if profile.protocol == "deepseek":
        path = urllib.parse.urlsplit(base).path
        if path.endswith("/tools/asr"):
            return base
        return base + ("/tools/asr" if path.endswith("/v1") else "/v1/tools/asr")
    return base + "/audio/transcriptions"


class SttError(Exception):
    """Sanitized failure, without credentials or response bodies."""


class SttUnavailable(SttError):
    """Transport or service outage, distinct from an unusable transcription."""


async def transcribe(profile, audio, fmt, language, *, probe=False):
    if not fmt.valid() or not audio or len(audio) > MAX_AUDIO or len(audio) % 2:
        raise SttError("Invalid audio")
    if profile.missing_key:
        raise SttError("Missing speech API key")
    try:
        async with asyncio.timeout(profile.timeout):
            if profile.kind == "wyoming":
                from providers import _is_lan
                p = urllib.parse.urlsplit(profile.endpoint)
                infos = await asyncio.get_running_loop().getaddrinfo(
                    p.hostname, p.port, type=socket.SOCK_STREAM)
                if not infos or any(not _is_lan(i[4][0]) for i in infos):
                    raise SttError("Non-local Wyoming endpoint")
                async with AsyncTcpClient(infos[0][4][0], p.port) as client:
                    lang = speech_language(language)
                    selected = lang if lang in ("it", "en") else language
                    await client.write_event(Transcribe(language=selected, name=profile.model or None).event())
                    await client.write_event(AudioStart(fmt.rate, fmt.width, fmt.channels).event())
                    for pos in range(0, len(audio), 8192):
                        await client.write_event(AudioChunk(fmt.rate, fmt.width, fmt.channels,
                                                            audio[pos:pos + 8192]).event())
                    await client.write_event(AudioStop().event())
                    while (event := await client.read_event()) is not None:
                        if Transcript.is_type(event.type):
                            result = Transcript.from_event(event).text
                            if isinstance(result, str) and (probe or result.strip()):
                                return result.strip()[:4000]
                        if Error.is_type(event.type):
                            break
            elif profile.kind == "api":
                from providers import endpoint_url, ProviderResolver
                endpoint_url(profile.endpoint, "api")
                buf = io.BytesIO()
                with wave.open(buf, "wb") as wav:
                    wav.setnchannels(fmt.channels)
                    wav.setsampwidth(fmt.width)
                    wav.setframerate(fmt.rate)
                    wav.writeframes(audio)
                form = aiohttp.FormData()
                form.add_field("file", buf.getvalue(), filename="audio.wav", content_type="audio/wav")
                if profile.protocol == "openai":
                    form.add_field("model", profile.model)
                    if language:
                        field = "languages[]" if profile.model == "gpt-transcribe" else "language"
                        form.add_field(field, speech_language(language))
                headers = {"Authorization": "Bearer " + profile.api_key} if profile.api_key else {}
                connector = aiohttp.TCPConnector(resolver=ProviderResolver(False), use_dns_cache=False)
                async with aiohttp.ClientSession(connector=connector, trust_env=False) as client:
                    async with client.post(api_transcription_url(profile), data=form,
                                           headers=headers, allow_redirects=False) as response:
                        if response.status >= 500 or response.status == 429:
                            raise SttUnavailable("STT unavailable")
                        if not 200 <= response.status < 300:
                            raise SttError("STT unavailable")
                        data = bytearray()
                        async for chunk in response.content.iter_chunked(8192):
                            data.extend(chunk)
                            if len(data) > 65536:
                                raise SttError("STT response too large")
                        payload = json.loads(data)
                        result = payload.get("text") if isinstance(payload, dict) else None
                        if isinstance(result, str) and (probe or result.strip()):
                            return result.strip()[:4000]
    except (OSError, TimeoutError, aiohttp.ClientConnectionError):
        raise SttUnavailable("STT unavailable") from None
    except (ValueError, aiohttp.ClientError, KeyError, TypeError):
        pass
    raise SttError("STT unavailable")


def speech_language(language):
    return (language or "").lower().replace("_", "-").partition("-")[0]


class SttRuntime:
    def __init__(self, config, vault=None, provider=transcribe, *, diagnostics=None, accelerator=None,
                 observer=None, simple_enabled=False):
        self.config = config.available()
        self.vault = vault or AudioVault()
        self.provider = provider
        self.accelerator = accelerator if config.primary.kind == "wyoming" else None
        self.diagnostics = deque(maxlen=128 if diagnostics is None else 0)
        self.diagnostics_sink = diagnostics
        self.audio_debug = AudioDebug()
        self.observers = {}
        self.active_languages = set()
        self.observer = observer
        self.simple_enabled = simple_enabled

    @property
    def languages(self):
        if not self.accelerator:
            return ()
        enabled = getattr(self.accelerator, "languages", None)
        return enabled if isinstance(enabled, (tuple, set, frozenset)) else ("it",)

    @property
    def observer(self):
        return self.observers.get("it")

    @observer.setter
    def observer(self, value):
        if value is None:
            self.observers.pop("it", None)
        else:
            self.observers["it"] = value

    @property
    def simple_enabled(self):
        return "it" in self.active_languages

    @simple_enabled.setter
    def simple_enabled(self, value):
        if value:
            self.active_languages.add("it")
        else:
            self.active_languages.discard("it")

    async def _paired(self, audio, trace, observer, lang, options):
        from vosk_shadow import CONFLICT, select_command
        # One Vosk process shared with debug. No queue and no unbounded wait.
        try:
            job = observer.begin(bytes(audio))
        except Exception:
            job = None
        if job is None:
            trace["vosk"] = {"status": "busy"}
            return await self.accelerator.try_decode(audio, **options)
        free = await self.accelerator.try_decode(audio, profile="paired", **options)
        try:
            report = await asyncio.wait_for(asyncio.shield(job), timeout=.18)
        except Exception:
            report = {"status": "error"}
        trace["vosk"] = report
        views = free.readings if isinstance(free, Disagreement) else (free,)
        if any(isinstance(v, str) and (_QTSS_CREDIT.fullmatch(v.strip())
                                      or _ELLIPSIS_ONLY.fullmatch(v.strip())) for v in views):
            return ""
        commands = getattr(observer.predict, "commands", ())
        if lang == "it" and isinstance(free, Disagreement) and not all(free.readings):
            # One uncertain verb and one silent view can never authorize a call,
            # even if the constrained recognizer supplies a plausible verb.
            from italian_dictionary import heating_hint
            hint = heating_hint(free.readings[0] or free.readings[1])
            if hint:
                heard = report.get("text", "")
                prefix, _, tail = heard.partition(" ")
                target = hint.partition(" ")[2]
                if (hint in commands and report.get("status") in {"outside", "candidate"}
                        and (heard == target or (tail == target and prefix not in
                             {"non", "no", "accendi", "attiva", "annulla"}))):
                    trace["heating_question"] = True
                    return free
                if report.get("status") == "candidate":
                    trace["vosk_conflict"] = True
                    return CONFLICT
                return None
        supplemental = free == "" and report.get("status") == "candidate"
        if supplemental:
            # Silence is not a second vote. Only use the alternate view as a veto
            # or confirmation, never as the primary text on its own.
            check = await self.accelerator.try_decode(audio, profile="speech_check", **options)
        else:
            check = free
        chosen = select_command(report, check if check is not None else free, commands,
                                supplemental=supplemental, language=lang)
        if chosen is not None:
            if chosen == CONFLICT:
                trace["vosk_conflict"] = True
            else:
                trace["vosk_text"] = chosen
            return chosen
        if isinstance(free, Disagreement) and not all(free.readings):
            return None
        return free

    async def run(self, profile, audio, fmt, language, stage, *, trace=None, simple=False):
        start = time.monotonic()
        timing = {}
        result = None
        provider = profile.kind
        lang = speech_language(language)
        observer = self.observers.get(lang)
        options = {"language": lang} if lang == "en" else {}
        try:
            if (trace is not None and self.accelerator and stage == "primary"
                    and profile.kind == "wyoming" and fmt.valid()
                    and 8000 <= len(audio) <= MAX_FIRST_PASS_BYTES and len(audio) % 2 == 0
                    and lang in self.languages):
                if simple and observer and len(audio) <= 5*32000:
                    result = await self._paired(audio, trace, observer, lang, options)
                else:
                    result = await self.accelerator.try_decode(audio, **options)
                timing["first_pass_ms"] = round((time.monotonic() - start) * 1000)
                if isinstance(result, Disagreement):
                    fallback = self.config.fallback
                    if any(_QTSS_CREDIT.fullmatch(v.strip()) or _ELLIPSIS_ONLY.fullmatch(v.strip())
                           for v in result.readings):
                        result = ""
                    elif trace.get("heating_question") or (
                            fallback and fallback.clarify_disagreement):
                        # The reference, not the user-visible text, conveys uncertainty.
                        # Neither reading belongs in the normal diagnostic log or on Wyoming.
                        trace["disagreement"] = result
                        result = "[Audio poco chiaro]"
                    else:
                        result = None
                if result is not None:
                    provider = ("vosk" if trace.get("vosk_text") else
                                "vosk-conflict" if trace.get("vosk_conflict") else "parakeet")
            if result is None:
                started = time.monotonic()
                try:
                    result = await self.provider(profile, audio, fmt, language)
                finally:
                    timing["primary_ms" if stage == "primary" else "fallback_ms"] = round(
                        (time.monotonic() - started) * 1000)
                if observer and trace and trace.get("vosk") and result:
                    # A missing introduction can send the utterance to Wyoming.
                    # Do not let a conflicting local reading bypass the veto.
                    from vosk_shadow import CONFLICT, select_command, short_form
                    commands = getattr(observer.predict, "commands", ())
                    if (short_form(result) in commands
                            and select_command(trace["vosk"], result, commands, language=lang) == CONFLICT):
                        trace["vosk_conflict"] = True
                        provider, result = "vosk-conflict", CONFLICT
            # Neither a standalone subtitle credit nor ellipses should enter
            # the audio vault or count as a reply to a clarification.
            if isinstance(result, str) and (
                _QTSS_CREDIT.fullmatch(result.strip()) or _ELLIPSIS_ONLY.fullmatch(result)
            ):
                result = ""
            if lang == "en" and (trace or {}).get("vosk_conflict"):
                return "[Unclear audio]"
            return result
        finally:
            event = {"stage": stage, "provider": provider,
                     "latency_ms": round((time.monotonic()-start)*1000),
                     "success": result is not None, **timing}
            if fmt.valid():
                event["audio_ms"] = round(len(audio) / 32)
            if result == "":
                event["no_speech"] = True
            if trace is not None:
                trace.update(event)
            if self.diagnostics_sink is None:
                self.diagnostics.append(event)
            elif self.diagnostics_sink.maximum:
                self.diagnostics_sink.stt(event)

    async def primary(self, turn, token, audio, fmt, language, session=None, *, revision=None,
                      debug_epoch=None, trial=False):
        if trial and self.config.primary.kind != "wyoming":
            raise SttError("Voice trial requires local STT")
        lang = speech_language(language)
        observer = self.observers.get(lang)
        trace = {"language": lang} if valid_session(session) and valid_ref(turn) and valid_ref(token) else None
        result = None
        try:
            result = await self.run(self.config.primary, audio, fmt, language, "primary", trace=trace,
                                    simple=lang in self.active_languages and not trial and revision is not None)
        finally:
            if (debug_epoch is not None and trace is not None and fmt.valid()
                    and 0 < len(audio) <= MAX_AUDIO and len(audio) % 2 == 0):
                sample = bytes(audio)
                item_id = self.audio_debug.capture(debug_epoch, session, turn, sample, result, trace)
                if (item_id and observer and self.config.primary.kind == "wyoming"
                        and 8000 <= len(sample) <= MAX_FIRST_PASS_BYTES
                        and lang in ("it", "en")):
                    try:
                        if "vosk" in trace:
                            self.audio_debug.set_vosk(item_id, trace["vosk"])
                        else:
                            observer.submit(self.audio_debug, item_id, sample)
                    except Exception:
                        self.audio_debug.set_vosk(item_id, {"status": "error"})
        if trial:
            return ""
        # A transcript still belongs to its original configuration when audio retention is off.
        if result and (revision is not None or self.config.fallback or self.accelerator) and valid_session(session):
            self.vault.put(turn, token, audio, fmt, session, retain=bool(self.config.fallback))
            record = self.vault.records[turn]
            record.language = lang
            record.provider = trace["provider"]
            record.latency_ms = trace["latency_ms"]
            record.revision = revision
            record.disagreement = trace.get("disagreement")
            record.vosk_text = trace.get("vosk_text")
            record.vosk_conflict = trace.get("vosk_conflict", False)
        return result

    async def correct(self, session, turns, language, *, local=False):
        fallback = self.config.primary if local else self.config.fallback
        if local and (fallback.kind != "wyoming" or not self.config.fallback):
            raise SttError("Local fallback unavailable")
        if not fallback or len(turns) != 2:
            raise SttError("Fallback unavailable")
        if not valid_session(session) or not all(map(valid_ref, turns)) or turns[0] == turns[1]:
            raise SttError("Audio unavailable")
        records = [self.vault.get(session, turn) for turn in turns]
        if not all(record and record.audio for record in records):
            raise SttError("Audio unavailable")

        async def correct_record(record):
            start = time.monotonic()
            text = await self.run(fallback, record.audio, record.format, language, "fallback")
            if not text:
                raise SttError("No speech in fallback transcript")
            return text, round((time.monotonic() - start) * 1000)

        if fallback.kind == "api":
            first = asyncio.create_task(correct_record(records[0]))

            async def correct_second():
                # Skip the second request if the first already failed.
                if first.done():
                    first.result()
                return await correct_record(records[1])

            second = asyncio.create_task(correct_second())
            try:
                results = await asyncio.gather(first, second)
            except BaseException as exc:
                for task in (first, second):
                    if not task.done() and not task.cancelling():
                        task.cancel()
                partial = await asyncio.gather(first, second, return_exceptions=True)
                # Never replace a partial interpretation (possibly a negation)
                # with a fresh local pair. Only a genuine outage permits that.
                if isinstance(exc, SttUnavailable) and any(
                        not isinstance(item, (SttUnavailable, asyncio.CancelledError))
                        for item in partial):
                    raise SttError("Incomplete fallback") from None
                raise
        else:
            results = [await correct_record(record) for record in records]

        corrected, timings = zip(*results)
        return list(corrected), list(timings)

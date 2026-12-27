"""Install verified English and Italian speech assets at first boot. Never access a home recording."""
import asyncio
from dataclasses import replace
import fcntl
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import socket
import time
import tarfile
import tempfile
import urllib.request
from zipfile import ZipFile

import numpy as np
from home_profile import write_json
from italian_stt import MODEL_FILES, PROMPTS, _build_decoder, model_dir, verify_model
from providers import ProviderConfig, _is_lan, initial_providers, wyoming_request_id
from stt import SttProfile
import vosk_worker

PARAKEET = ("https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/"
            "sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8.tar.bz2",
            "45894326b0394a80b928be7f80dad937e94275acd0ebbd8de356c95f4d539f9d")
VOSK = ("https://alphacephei.com/vosk/models/vosk-model-small-it-0.22.zip",
        "9ec65e75861d1c6c2e457cccd932705340dcdf233f5b239f00733b4de0bf3267")
VOSK_EN = ("https://alphacephei.com/vosk/models/vosk-model-small-en-us-0.15.zip",
           "30f26242c4eb449f948e42cb302dd7a686cb29a3423a8367f99ff41780942498")
WHEEL = ("https://files.pythonhosted.org/packages/fc/ca/83398cfcd557360a3d7b2d732aee1c5f6999f68618d1645f38d53e14c9ff/"
         "vosk-0.3.45-py3-none-manylinux_2_12_x86_64.manylinux2010_x86_64.whl",
         "25e025093c4399d7278f543568ed8cc5460ac3a4bf48c23673ace1e25d26619f")


def fetch(spec, path):
    url, expected = spec
    print("Downloading", url.rsplit("/", 1)[-1], flush=True)
    digest = hashlib.sha256()
    with urllib.request.urlopen(url, timeout=120) as response, path.open("xb") as dest:
        while chunk := response.read(1024 * 1024):
            digest.update(chunk)
            dest.write(chunk)
            if dest.tell() > 1024**3:
                raise ValueError("Unexpected archive size")
    if digest.hexdigest() != expected:
        raise ValueError("Archive checksum mismatch")
    return path


async def synthesize(host, port, text):
    from wyoming.audio import AudioChunk, AudioStop
    from wyoming.client import AsyncTcpClient
    from wyoming.tts import Synthesize

    frames = bytearray()
    rate = None
    async with asyncio.timeout(30), AsyncTcpClient(host, port) as client:
        await client.write_event(Synthesize(text=text).event())
        while event := await client.read_event():
            if AudioStop.is_type(event.type):
                break
            if AudioChunk.is_type(event.type):
                chunk = AudioChunk.from_event(event)
                if (chunk.channels != 1 or chunk.width != 2 or not 8000 <= chunk.rate <= 48000
                        or rate not in (None, chunk.rate)):
                    raise ValueError("Expected mono PCM16")
                rate = chunk.rate
                frames.extend(chunk.audio)
                if len(frames) > 2_000_000:
                    raise ValueError("Unexpected audio duration")
    if not frames:
        raise ValueError("Piper returned no audio")
    raw = np.frombuffer(frames, dtype="<i2").astype(np.float32) / 32768
    if rate == 16000:
        return raw
    return np.interp(np.arange(0, len(raw), rate / 16000), np.arange(len(raw)), raw).astype(np.float32)


def parakeet(work, target):
    with tarfile.open(fetch(PARAKEET, work / "asr.tar.bz2"), "r|bz2") as bundle:
        for member in bundle:
            name = Path(member.name).name
            if name in MODEL_FILES and member.isfile():
                with bundle.extractfile(member) as src, (target / name).open("xb") as dst:
                    shutil.copyfileobj(src, dst)
    verify_model(target)


def prompts(target, language, model):
    prefix = "PIPER_EN" if language == "en" else "PIPER"
    host = os.environ.get(prefix + "_IP", "")
    if host == "piper-" + language and os.getenv("HYBRID_SPEECH_MODE") == "managed":
        for attempt in range(90):
            try:
                address = socket.gethostbyname(host)
                if not _is_lan(address):
                    raise ValueError("Piper must resolve to a local address")
                with socket.create_connection((address, 10200), timeout=2):
                    host = address
                    break
            except OSError:
                if attempt == 89:
                    raise
                time.sleep(2)
    if not _is_lan(host):
        raise ValueError(f"Set {prefix}_IP to a private IP running {language} Wyoming Piper")
    port = int(os.getenv(prefix + "_PORT", "10200"))
    if os.getenv("HYBRID_SPEECH_MODE") == "managed":
        calibrate(target, language, model, host, port)
    else:
        write_prompts(target, language, host, port)


def calibrate(target, language, model, host, port):
    """Check a new pair with independent synthetic speech before it enters the volume."""
    phrase = {"it": "accendi la luce della cucina", "en": "turn on the kitchen light"}[language]
    samples = []
    for _ in range(4):
        signal = asyncio.run(synthesize(host, port, phrase))
        samples.append((signal.clip(-1, .9999) * 32768).astype("<i2").tobytes())

    # Piper output varies on each synthesis. Never retry a household request or
    # accept one decoder view by itself. Only the two introductions are saved.
    for attempt in range(1, 7):
        write_prompts(target, language, host, port)
        decode = _build_decoder(model, (language,), prompt_dir=target)
        try:
            for audio in samples:
                result = decode(audio, language=language)
                if not isinstance(result, str) or result.casefold().strip().rstrip(".!") != phrase:
                    break
            else:
                print(f"Verified {language} speech prompts on attempt {attempt}", flush=True)
                return
        finally:
            del decode
    raise ValueError(f"Unable to validate {language} speech prompts. Check Piper and retry setup.")


def write_prompts(target, language, host, port):
    for name, phrase in PROMPTS[language]:
        pcm = asyncio.run(synthesize(host, port, phrase))
        active = np.flatnonzero(np.abs(pcm) > .01)
        if not active.size:
            raise ValueError("Piper returned silence")
        clip = pcm[:active[-1] + 1400]
        if not 3200 <= clip.size <= 32000 or not np.isfinite(clip).all() or np.max(np.abs(clip)) > 1:
            raise ValueError("Invalid introduction")
        np.save(target / (name + ".npy"), clip, allow_pickle=False)


def vosk(work, target, language="it"):
    with ZipFile(fetch(WHEEL, work / "wheel.zip")) as wheel:
        (target / "libvosk.so").write_bytes(wheel.read("vosk/libvosk.so"))
    spec = VOSK_EN if language == "en" else VOSK
    with ZipFile(fetch(spec, work / (language + ".zip"))) as bundle:
        for member in bundle.infolist():
            parts = Path(member.filename).parts
            if not parts or parts[0] != vosk_worker.MODELS[language][0] or ".." in parts:
                raise ValueError("Unexpected Vosk archive path")
            if not member.is_dir():
                path = target.joinpath(*parts)
                path.parent.mkdir(parents=True, exist_ok=True)
                with bundle.open(member) as src, path.open("xb") as dst:
                    shutil.copyfileobj(src, dst)
    vosk_worker.verify(target, language)
    (target / "simple.enabled").touch()


def requested_languages():
    return [lang for lang, flag in (("en", "INSTALL_ENGLISH_SPEECH"), ("it", "INSTALL_ITALIAN_SPEECH"))
            if os.environ.get(flag) == "true"]


def log_speech_routes(speech):
    def engine(profile):
        if not profile or profile.kind == "none":
            return "off"
        if profile.kind == "wyoming":
            return "local Wyoming"
        return "DeepSeek speech API" if profile.protocol == "deepseek" else "OpenAI-compatible speech API"

    print(f"Saved speech recognition primary: {engine(speech.primary)}. Fallback: {engine(speech.fallback)}.", flush=True)


def install(data, languages=None):
    cfg = Path(os.getenv("SCRIPT_AGENT_PROVIDER_CONFIG", str(data / "providers.json")))
    existing = cfg.exists()
    stored = ProviderConfig.load(cfg) if existing else ProviderConfig.parse(initial_providers())
    managed = os.getenv("HYBRID_SPEECH_MODE") in ("managed", "external")
    request = os.getenv("HYBRID_WYOMING_SETUP_ID", "") if managed else ""
    applied = data / ".wyoming-setup.json"
    marker = wyoming_request_id(request) if request else None
    # Older installations wrote the unmodified request, including manually chosen IDs.
    switching = bool(request) and (not applied.exists() or applied.read_text() not in (
        json.dumps(request), json.dumps(marker)))
    if languages is None:
        languages = requested_languages()
    if not languages:
        if switching:
            raise ValueError("Enable at least one speech language to switch to local Wyoming")
        log_speech_routes(stored.stt)
        return

    speech = stored.stt
    if not switching and (speech.primary.kind == "api" or (managed and stored.mode == "api")):
        log_speech_routes(speech)
        print("Keeping saved speech settings. Select local Wyoming in setup or change speech routing in Settings.", flush=True)
        return

    profile = stored
    if switching or not existing or managed:
        primary = SttProfile.parse({"kind": "wyoming", "endpoint": os.getenv("WYOMING_STT", ""),
                                    "model": speech.primary.model if speech.primary.kind == "wyoming" else "",
                                    "timeout": speech.primary.timeout})
        fallback = speech.fallback
        if switching and fallback and fallback.kind == "api":
            fallback = None
        profile = replace(stored, mode="hybrid" if stored.mode == "api" else stored.mode,
                          stt=replace(speech, primary=primary, fallback=fallback))
    if profile.stt.primary.kind != "wyoming":
        raise ValueError("Set the primary STT to a local Wyoming server before provisioning")

    import sherpa_onnx  # noqa: F401
    if platform.machine() != "x86_64":
        raise RuntimeError("The bundled Vosk installer requires Linux x86-64")
    root = model_dir(data)
    if root.is_symlink():
        raise ValueError("Unexpected Parakeet symlink")
    if root.exists():
        verify_model(root)
    else:
        with tempfile.TemporaryDirectory(dir=data, prefix=".models-") as tmp:
            stage = Path(tmp) / root.name
            stage.mkdir()
            parakeet(Path(tmp), stage)
            stage.rename(root)
    for lang in languages:
        flag = root / ("enabled" if lang == "it" else "en.enabled")
        if not flag.is_file() or not all((root / (stem + ".npy")).is_file() for stem, _ in PROMPTS[lang]):
            with tempfile.TemporaryDirectory(dir=data, prefix=".prompts-") as tmp:
                prompts(Path(tmp), lang, root)
                for stem, _ in PROMPTS[lang]:
                    name = stem + ".npy"
                    (Path(tmp) / name).replace(root / name)
        dest = data / ("vosk-" + lang)
        if dest.exists() or dest.is_symlink():
            vosk_worker.verify(dest, lang)
        else:
            with tempfile.TemporaryDirectory(dir=data, prefix=".models-") as tmp:
                stage = Path(tmp) / dest.name
                stage.mkdir()
                vosk(Path(tmp), stage, lang)
                stage.rename(dest)
        flag.touch(exist_ok=True)
    if not existing or profile != stored:
        profile.save(cfg)
    if switching:
        write_json(applied, marker)
    log_speech_routes(profile.stt)


if __name__ == "__main__":
    os.umask(0o077)
    with Path("/data/.provision.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        install(Path("/data"))

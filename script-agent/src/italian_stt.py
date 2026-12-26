"""Shared local English and Italian Parakeet first pass. Distinguish conflicting speech from technical failures."""
import asyncio
import hashlib
import logging
import re
import threading
import unicodedata
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

_LOGGER = logging.getLogger(__name__)
MODEL_FILES = {
    "decoder.int8.onnx": "0222a86147299d4dee90edf95b6d13827edb42ad8b7c9cf0b2582f030937c0b5",
    "encoder.int8.onnx": "d3b34b1c10a55f1346d8d7d9ab20e162ecda65dc128c3eb46cc80580d5e126ec",
    "encoder.int8.weights": "20ae5418d9d0a91e0ebe711d1c308dc01b63995aa7e46da42ab2b4e53106e98f",
    "joiner.int8.onnx": "cbd02f3696e9944970111fb439d9c3fd365a80374565f13f2b9c7007d253fc98",
    "tokens.txt": "d58544679ea4bc6ac563d1f545eb7d474bd6cfa467f0a6e2c1dc1c7d37e3c35d"
}


def verify_model(directory):
    """Check all external weights before handing files to the native runtime."""
    for name, expected in MODEL_FILES.items():
        with (directory / name).open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                raise ValueError("Unexpected Parakeet model")


# The clips contain no commands or device names. Require the complete introduction
# followed by a boundary, so nothing from the user's sentence gets trimmed.
_PREFIXES = tuple(re.compile(r"^" + pattern + r"(?:[.!,:\s]+|$)", re.I) for pattern in (
    r"ciao[, ]+(?:l['’])?assistente", r"ti parlo in italiano"))
PROMPTS = {
    "it": (("ciao-assistente", "Ciao, assistente."), ("italiano", "Ti parlo in italiano.")),
    "en": (("hello-assistant", "Hello, assistant."), ("english", "I speak English.")),
}
PREFIXES = {"it": _PREFIXES, "en": tuple(
    re.compile(r"^" + pattern + r"(?:[.!,:\s]+|$)", re.I)
    for pattern in (r"hello[, ]+assistant", r"i speak english"))}
_BAD = re.compile(r"[<>\r\n\0\uFFFD]|\.{2}|…")


def _without_intro(i, text, language="it"):
    if not isinstance(text, str) or len(text) > 400 or _BAD.search(text):
        return None
    match = PREFIXES[language][i].match(text.strip())
    if not match:
        return None
    value = text.strip()[match.end():]
    if any(p.match(value) for p in PREFIXES[language]):
        return None
    return value


def _normal(text):
    clean = " ".join(unicodedata.normalize("NFC", text).casefold().split()).rstrip(".!")
    # Allow a pause inside a two-word room only. Never change the actual text
    # passed to the coordinator, decimal commas, questions or confirmation.
    return re.sub(r"^((?:accendi|spegni) la luce in [a-zàèéìòù]+), ([a-zàèéìòù]{3,})$",
                  r"\1 \2", clean)


@dataclass(frozen=True)
class Disagreement:
    """Untrusted alternatives for the local coordinator, never a command."""
    readings: tuple[str, str] = field(repr=False)


def decode_views(views, *, partial=False, language="it"):
    """Keep disagreements distinct from unusable audio and decoder errors."""
    if len(views) != 2:
        return None
    first, second = (_without_intro(i, text, language) for i, text in enumerate(views))
    if first is None or second is None:
        return None
    if _normal(first) != _normal(second):
        if not partial and (not _normal(first) or not _normal(second)):
            return None
        return Disagreement((first, second))
    return first if _normal(first) else ""


def agree(views):
    """Only agreed text is usable for a standalone transcription."""
    result = decode_views(views)
    return result if isinstance(result, str) else None


def _prepare_pcm(pcm, *, trim=True):
    """Boost quiet speech and shorten only quiet edges of Parakeet's private input."""
    import numpy as np

    # 10 ms RMS frames. Preserve normal-level recordings and samples too
    # short to reliably distinguish speech from the noise floor.
    width = 160
    if len(pcm) < 25 * width:
        return pcm
    peak = float(np.max(np.abs(pcm)))
    if not 0.001 <= peak < 0.08:
        return pcm
    full = len(pcm) // width * width
    blocks = pcm[:full].reshape(-1, width)
    rms = np.sqrt(np.mean(blocks * blocks, axis=1))
    if full < len(pcm):
        rms = np.append(rms, np.sqrt(np.mean(pcm[full:] ** 2)))
    floor, speech = np.percentile(rms, (10, 98))
    threshold = 24 / 32768
    if speech < max(threshold, 4 * floor):
        return pcm
    active = np.flatnonzero(rms >= threshold)
    if len(active) < 6:
        return pcm
    gain = min(8.0, 0.08 / peak)
    if not trim:
        return pcm * gain

    # Keep 400 ms on both sides. If the proposed cut contains even a softer
    # burst (e.g. a negation or a second name), preserve that entire edge.
    def quiet(edge):
        if not len(edge):
            return False
        size = min(5, len(edge))
        averages = np.convolve(edge, np.ones(size) / size, mode="valid")
        return np.max(averages) < max(6 / 32768, floor * 2.5)

    start = max(0, int(active[0]) - 40)
    stop = int(active[-1]) + 41
    left = start * width if quiet(rms[:start]) else 0
    right = stop * width if quiet(rms[stop:]) else len(pcm)
    return pcm[left:right] * gain


def _speech_check(pcm):
    """Alternate local reading for two blank views. Only corroborates an exact candidate."""
    import numpy as np
    spectrum = np.fft.rfft(pcm)
    hz = np.fft.rfftfreq(len(pcm), 1/16000)
    audio = np.fft.irfft(spectrum/(1+(100/np.maximum(hz, .01))**2), n=len(pcm)).astype("float32")
    rms = np.sqrt(np.mean(audio[:len(audio)//160*160].reshape(-1, 160)**2, axis=1))
    active = np.flatnonzero(rms > max(.0007, np.percentile(rms, 10)*3))
    if not len(active):
        return pcm
    start, end = int(active[0])*160, (int(active[-1])+1)*160
    audio = audio[max(0, start-3200):end+3200]
    return audio * min(48., .35/max(1e-5, float(np.max(abs(audio)))))


def _clips(directory, language):
    import numpy as np

    clips = []
    for stem, _ in PROMPTS[language]:
        path = directory / (stem + ".npy")
        if path.stat().st_size > 160000:
            raise ValueError("Oversized introduction")
        clip = np.load(path, allow_pickle=False)
        if (clip.dtype != np.float32 or clip.ndim != 1 or not 3200 <= clip.size <= 32000
                or not np.isfinite(clip).all() or np.max(np.abs(clip)) > 1):
            raise ValueError("Invalid introduction")
        clips.append(np.concatenate((clip, np.zeros(2100, dtype=np.float32))))
    return clips


def _build_decoder(directory, languages=("it",), *, prompt_dir=None):
    import numpy as np
    import sherpa_onnx

    verify_model(directory)
    clips = {}
    for language in languages:
        try:
            clips[language] = _clips(prompt_dir or directory, language)
        except (ValueError, OSError, EOFError):
            _LOGGER.warning("Invalid %s speech prompts, using Wyoming for this language", language)
    if not clips:
        raise ValueError("No valid speech prompts")
    model = sherpa_onnx.OfflineRecognizer.from_transducer(
        encoder=str(directory / "encoder.int8.onnx"), decoder=str(directory / "decoder.int8.onnx"),
        joiner=str(directory / "joiner.int8.onnx"), tokens=str(directory / "tokens.txt"),
        model_type="nemo_transducer", num_threads=4, provider="cpu")

    def decode(audio, *, profile="live", language="it"):
        pcm = np.frombuffer(audio, dtype="<i2").astype(np.float32) / 32768
        if not np.any(pcm):
            return ""
        if profile == "speech_check":
            pcm = _speech_check(pcm)
        elif profile != "raw":
            pcm = _prepare_pcm(pcm, trim=profile in ("live", "paired"))
        views = []
        for clip in clips[language]:
            stream = model.create_stream()
            stream.accept_waveform(16000, np.concatenate((clip, pcm)))
            model.decode_stream(stream)
            views.append(stream.result.text)
            if _without_intro(len(views) - 1, views[-1], language) is None:
                return None
        # Both profiles pass through Vosk arbitration before any transcript is used.
        return decode_views(views, partial=profile in ("paired", "speech_check"), language=language)
    decode.languages = frozenset(clips)
    return decode


PCM_BYTES_PER_SECOND = 16000 * 2
MAX_FIRST_PASS_BYTES = 15 * PCM_BYTES_PER_SECOND


def decode_timeout(byte_count):
    """Allow both local passes to finish on longer clips, preserving the short-turn budget."""
    seconds = min(byte_count, MAX_FIRST_PASS_BYTES) / PCM_BYTES_PER_SECOND
    return 1.5 + 0.2 * max(0, seconds - 6)


class LocalSTT:
    """One bounded worker shared by the live loop and independent web testers."""
    def __init__(self, decoder, timeout=None):
        self._decoder = decoder
        self.languages = getattr(decoder, "languages", ("it",))
        self._timeout = timeout
        self._busy = threading.Lock()
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="parakeet-asr")

    def _submit(self, audio, **options):
        if not self._busy.acquire(blocking=False):
            return None
        try:
            job = self._pool.submit(self._decoder, audio, **options)
        except RuntimeError:
            self._busy.release()
            return None
        # A cancellation/timeout cannot interrupt a running native call.
        job.add_done_callback(lambda _: self._busy.release())
        return job

    def replay(self, audio, profile, *, language="it"):
        """One local pass, no queue or fallback when the native worker is busy."""
        if profile not in ("raw", "gain", "live") or not 8000 <= len(audio) <= MAX_FIRST_PASS_BYTES:
            raise ValueError("Unsupported replay")
        job = self._submit(audio, profile=profile, **({"language": language} if language != "it" else {}))
        if job is None:
            raise RuntimeError("Busy")
        return job.result(timeout=decode_timeout(len(audio)))

    async def try_decode(self, audio, *, profile=None, language="it"):
        options = {"profile": profile} if profile else {}
        if language != "it":
            options["language"] = language
        job = self._submit(audio, **options)
        if job is None:
            return None
        try:
            timeout = decode_timeout(len(audio)) if self._timeout is None else self._timeout
            return await asyncio.wait_for(asyncio.wrap_future(job), timeout=timeout)
        except asyncio.CancelledError:
            raise
        except Exception:
            return None

    def close(self):
        self._pool.shutdown(wait=False, cancel_futures=True)


ItalianSTT = LocalSTT  # Compatibility with existing installations and scripts.


def model_dir(data):
    legacy = data / "parakeet-it"
    return legacy if legacy.is_dir() else data / "parakeet"


def load_italian_stt(directory, primary):
    """Opt in locally. Missing optional libraries or models leave Wyoming active."""
    languages = [lang for lang, flag in (("it", "enabled"), ("en", "en.enabled"))
                 if (directory / flag).is_file()]
    if primary.kind != "wyoming" or not languages:
        return None
    try:
        return LocalSTT(_build_decoder(directory, languages))
    except Exception:
        _LOGGER.warning("Parakeet unavailable, using configured Wyoming provider")
        return None

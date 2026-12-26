"""Private stdin/stdout worker. Only verified CPU binaries, no HA client or credentials."""
import array
import ctypes as ct
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time

MODEL = "vosk-model-small-it-0.22"
LIB_SHA = "85c4654de3acdeb99abab86eeb2a6e603927d37089597c0fcc33d8638dc2ccaf"
MODEL_SHA = "a76e03339e76020a857859759edfb7ca9bc3860de2a0831a1b3fff8df40a61fe"
MODELS = {
    "it": (MODEL, MODEL_SHA),
    "en": ("vosk-model-small-en-us-0.15", "3c616e64d2d39b4a68272d93a081b7ed5a77cad3a55566d3b2ad4aaf2fd87587"),
}
EN_CONTEXT = ["do not turn off", "don't turn on", "do not switch on", "never turn off",
              "if it is dark", "in ten minutes", "and then", "[unk]"] + (
    "not do don't no cancel never if when later tomorrow minutes after delay or and then except "
    "without stop wait only all lights light heater heating radiator fan switch television "
    "brightness percent please the in at of bedroom living room kitchen").split()
# These are listening alternatives only. Missing words must not turn a
# conditional, delayed or compound request into a confident short command.
CONTEXT = [
    "non spegnere lo studio", "non accendere la luce", "non attivare il riscaldamento",
    "non disattivare il termosifone", "se fa caldo", "o la cucina", "e la cucina",
    "annulla", "no", "sì", "[unk]",
] + ("fra tra dieci minuti dopo domani poi quando se solo ma tranne aspetta ho detto hai che "
     "come cosa perché voglio per cento venti senza anche più meno luce luci televisione ventilatore "
     "ventola led scrivania televisore non spegnere accendere ora ore alla alle un una musica "
     "il lo la le in nello nella del della dello").split() + [os.getenv("VOSK_ROOM_VARIANT", "obby")]


def _digest(path):
    if path.is_symlink() or not path.is_file():
        raise ValueError("Invalid asset")
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify(directory, language="it"):
    name, expected = MODELS[language]
    model = directory / name
    if (directory.is_symlink() or model.is_symlink() or
            _digest(directory / "libvosk.so") != LIB_SHA):
        raise ValueError("Unexpected Vosk runtime")
    digest = hashlib.sha256()
    for path in sorted(model.rglob("*"), key=lambda p: p.as_posix()):
        if path.is_symlink():
            raise ValueError("Invalid asset")
        if not path.is_dir():
            digest.update(f"{_digest(path)}  {path.relative_to(directory).as_posix()}\n".encode())
    if digest.hexdigest() != expected:
        raise ValueError("Unexpected Vosk model")


def _pcm(audio):
    signal = array.array("h", audio)
    if sys.byteorder != "little":
        signal.byteswap()
    return signal


def _percentile(values, q):
    index = (len(values)-1)*q
    low = int(index)
    return values[low] + (values[low+1]-values[low])*(index-low)


def _check_rumble(signal, power, covered, report):
    """Recheck rejected intervals only. Keep the original PCM and scores intact."""
    # Two cascaded first-order high-pass sections at 100 Hz, 16 kHz PCM.
    # Compare ALL energy, even below the original gate, to retain quiet syllables.
    pole = math.exp(-2*math.pi*100/16000)
    low, residual_low = signal[0], 0.
    inside = outside = raw_inside = raw_outside = 0.
    for frame, raw in enumerate(power):
        filtered = 0.
        for sample in signal[frame*160:(frame+1)*160]:
            low += (1-pole)*(sample-low)
            high = sample-low
            residual_low += (1-pole)*(high-residual_low)
            value = high-residual_low
            filtered += value*value
        if covered[frame]:
            inside += filtered
            raw_inside += raw
        else:
            outside += filtered
            raw_outside += raw
    if not raw_inside or not raw_outside or not inside:
        return
    share = 100*outside/(inside+outside)
    report["filtered_extra_pct"] = round(share, 2)
    # Demand selective suppression, not just a quieter recording.
    if outside <= .05*raw_outside and inside >= .20*raw_inside and share <= 3:
        report["status"] = "candidate"


def assess(audio, result, allowed):
    text = result.get("text", "")
    words = result.get("result", [])
    report = dict(text=text[:400], status="outside" if text else "empty")
    if text not in allowed or not words or text != " ".join(w["word"] for w in words):
        return report
    confidence = min(w["conf"] for w in words)
    report.update(confidence=round(confidence, 3), status="uncertain")
    if not .90 <= confidence <= 1:
        return report
    signal = _pcm(audio)
    # Estimate energy outside recognized intervals (10 ms frames, 50 ms tolerance).
    power = [sum(x*x for x in signal[i:i+160]) for i in range(0, len(signal)-159, 160)]
    if len(power) < 25 or not any(power):
        return report
    levels = sorted(math.sqrt(p) for p in power)
    threshold = max(4*_percentile(levels, .1), .07*_percentile(levels, .98))
    energy = [p if p > threshold**2 else 0 for p in power]
    total = sum(energy)
    if not total:
        return report
    covered = bytearray(len(power))
    for word in words:
        for i in range(max(0, int(word["start"]*100)-5), min(len(energy), int(word["end"]*100)+5)):
            covered[i] = 1
            energy[i] = 0
    extra = 100*sum(energy)/total
    report.update(extra_pct=round(extra, 2), status="candidate" if extra <= 15 else "extra")
    if extra > 15:
        _check_rumble(signal, power, covered, report)
    return report


class Engine:
    """Small binding to the offline Vosk C API. One model per worker."""
    def __init__(self, directory, language="it"):
        verify(directory, language)
        self.context = EN_CONTEXT if language == "en" else CONTEXT
        library = ct.CDLL(str(directory / "libvosk.so"))
        ptr, string, integer = ct.c_void_p, ct.c_char_p, ct.c_int

        def bind(name, result, *args):
            fn = getattr(library, "vosk_" + name)
            fn.argtypes, fn.restype = list(args), result
            return fn

        bind("set_log_level", None, integer)(-1)
        self.model = bind("model_new", ptr, string)(os.fsencode(directory / MODELS[language][0]))
        if not self.model:
            raise ValueError("Model unavailable")
        self.find = bind("model_find_word", integer, ptr, string)
        self.create = bind("recognizer_new_grm", ptr, ptr, ct.c_float, string)
        self.words = bind("recognizer_set_words", None, ptr, integer)
        self.accept = bind("recognizer_accept_waveform", integer, ptr, string, integer)
        self.final = bind("recognizer_final_result", string, ptr)
        self.free = bind("recognizer_free", None, ptr)

    def decode(self, audio, phrases):
        start = time.monotonic()
        known = {w for phrase in [*phrases, *self.context] for w in phrase.split()
                 if self.find(self.model, w.encode()) >= 0}
        allowed = [s for s in phrases if set(s.split()) <= known]
        if not allowed:
            return dict(status="unavailable")
        grammar = allowed + [s for s in self.context if set(s.split()) <= known]
        config = json.dumps(grammar, ensure_ascii=False).encode()
        rec = self.create(self.model, 16000, config)
        if not rec:
            raise ValueError("Decoder unavailable")
        try:
            self.words(rec, 1)
            signal = _pcm(audio)
            gain = min(48., .35*32768/max(1, max(map(abs, signal))))
            buf = array.array("h", (round(x*gain) for x in signal)).tobytes()
            if self.accept(rec, buf, len(buf)) < 0:
                raise ValueError("Decode failed")
            report = assess(audio, json.loads(self.final(rec)), allowed)
        finally:
            self.free(rec)
        report.update(ms=round(1000*(time.monotonic()-start)), phrases=len(allowed),
                      excluded=len(phrases)-len(allowed))
        return report


if __name__ == "__main__":
    os.nice(7)
    engine = Engine(Path(sys.argv[1]), sys.argv[2] if len(sys.argv) > 2 else "it")
    while line := sys.stdin.buffer.readline(131072):
        length, commands = json.loads(line)
        if not 8000 <= length <= 480000 or length % 2 or not 1 <= len(commands) <= 1024:
            break
        chunk = sys.stdin.buffer.read(length)
        if len(chunk) != length:
            break
        print(json.dumps(engine.decode(chunk, commands)), flush=True)
        del chunk, commands, line

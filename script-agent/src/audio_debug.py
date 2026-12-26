"""Opt-in live STT samples. Isolated from the fallback vault and diagnostic exports."""
import io
import re
import secrets
import threading
import time
import unicodedata
import wave
from collections import OrderedDict

MAX_ITEMS = 100
WINDOW = 24 * 3600


def _words(text):
    return re.findall(r"\w+", unicodedata.normalize("NFC", text).casefold())


def _errors(expected, heard):
    """Word-level Levenshtein distance with a single previous row."""
    row = list(range(len(heard) + 1))
    for i, word in enumerate(expected, 1):
        previous, row = row, [i]
        for j, other in enumerate(heard, 1):
            row.append(min(row[-1] + 1, previous[j] + 1, previous[j-1] + (word != other)))
    return row[-1]


def _suggestions(scored):
    """Repeated whole-phrase pairs only. Never feed these into the live parser."""
    groups = {}
    for item in scored:
        heard = " ".join(_words(item["transcript"]))
        if heard:
            groups.setdefault(heard, []).append(" ".join(_words(item["reference"])))
    return [dict(heard=heard, reference=refs[0], count=len(refs))
            for heard, refs in groups.items()
            if len(refs) >= 2 and len(set(refs)) == 1 and heard != refs[0]]


class AudioDebug:
    """One finite capture window, shared between the Wyoming loop and web threads."""

    def __init__(self, clock=time.monotonic):
        self._clock = clock
        self._lock = threading.Lock()
        self._samples = OrderedDict()
        self._epoch = None
        self._timer = None
        self._trial_until = None

    def _stop(self):
        if self._timer:
            self._timer.cancel()
        self._timer = self._epoch = None
        self._trial_until = None
        self._samples.clear()

    def _expire(self):
        if self._epoch and self._clock() >= self._deadline:
            self._stop()

    def _timeout(self, epoch):
        with self._lock:
            if self._epoch is epoch:
                self._stop()

    def start(self, *, trial=False):
        with self._lock:
            self._expire()
            if self._epoch:
                return False
            epoch = object()
            timer = threading.Timer(WINDOW, self._timeout, (epoch,))
            timer.daemon = True
            self._deadline = self._clock() + WINDOW
            timer.start()
            self._timer, self._epoch = timer, epoch
            self._trial_until = self._clock() + 600 if trial else None
            return True

    def end_trial(self):
        with self._lock:
            if self._trial_until is not None:
                self._trial_until = 0

    def stream_mode(self):
        # Pin the mode at the beginning of each utterance. Once the trial
        # expires, retain existing samples without collecting new ones.
        with self._lock:
            self._expire()
            if self._trial_until is None:
                return self._epoch, False
            if self._trial_until > self._clock():
                return self._epoch, True
            return None, False

    def stop(self):
        with self._lock:
            self._stop()

    def epoch(self):
        with self._lock:
            self._expire()
            return self._epoch

    def capture(self, epoch, session, turn, audio, transcript, trace):
        if epoch is None:
            return
        with self._lock:
            self._expire()
            if self._epoch is not epoch:
                return
            item_id = secrets.token_urlsafe(18)
            disagreement = trace.get("disagreement")
            readings = [r[:400] for r in disagreement.readings] if disagreement else []
            info = dict(id=item_id, language=trace.get("language", "it"), time=int(time.time()), duration_ms=round(len(audio)/32),
                        provider=trace.get("provider"), latency_ms=trace.get("latency_ms"),
                        transcript=transcript[:400] if transcript and not disagreement else "",
                        readings=readings, reference="", outcome="",
                        status=("error" if transcript is None else "disagreement" if disagreement
                                else "ok" if transcript else "no_speech"))
            self._samples[item_id] = ((session, turn), audio, info)
            if len(self._samples) > MAX_ITEMS:
                self._samples.popitem(last=False)
            return item_id

    def set_vosk(self, item_id, result):
        with self._lock:
            self._expire()
            sample = self._samples.get(item_id)
            if sample:
                sample[2]["vosk"] = result.copy()

    def finish(self, session, turn, plan, elapsed):
        with self._lock:
            self._expire()
            for key, _, info in reversed(self._samples.values()):
                if key == (session, turn) and not info["outcome"]:
                    info.update(outcome=plan.kind, command=(plan._command or "")[:400],
                                intent_ms=elapsed)
                    break

    def annotate(self, item_id, reference):
        expected = _words(reference)
        with self._lock:
            self._expire()
            sample = self._samples.get(item_id)
            if not sample:
                return False
            info = sample[2]
            # A disputed reading has no accepted transcript. Score it as missing.
            transcript = info["transcript"]
        # Leave the lock available to the audio loop while scoring long phrases.
        errors = _errors(expected, _words(transcript)) if expected else 0
        with self._lock:
            self._expire()
            if item_id not in self._samples:
                return False
            info.update(reference=reference, errors=errors, words=len(expected))
            return True

    def compare(self, item_id, engine):
        """Never hold the capture lock while decoding. Drop a stale comparison."""
        from italian_stt import Disagreement, MAX_FIRST_PASS_BYTES

        def current():
            with self._lock:
                self._expire()
                item = self._samples.get(item_id)
                if not item:
                    raise KeyError(item_id)
                return item[1], item[2]["reference"], item[2]["language"]

        audio, reference, language = current()
        expected = _words(reference)
        if not engine or not expected or not 8000 <= len(audio) <= MAX_FIRST_PASS_BYTES:
            raise ValueError("No local replay available")
        profiles = {}
        for profile in ("raw", "gain", "live"):
            start = time.monotonic()
            result = engine.replay(audio, profile, **({"language": language} if language != "it" else {}))
            elapsed = round(1000 * (time.monotonic() - start))
            if current()[1] != reference:
                raise ValueError("Reference changed")
            text = result if isinstance(result, str) else ""
            status = "disagreement" if isinstance(result, Disagreement) else "ok" if text else "empty"
            profiles[profile] = dict(text=text, status=status, ms=elapsed,
                                     errors=_errors(expected, _words(text)))
        return dict(profiles=profiles, reference=reference, words=len(expected))

    def delete(self, item_id):
        with self._lock:
            self._expire()
            return self._samples.pop(item_id, None) is not None

    def snapshot(self):
        with self._lock:
            self._expire()
            items = [info.copy() for _, _, info in reversed(self._samples.values())]
            remaining = max(0, self._deadline - self._clock()) if self._epoch else 0
            trial = max(0, self._trial_until - self._clock()) if self._trial_until is not None else None
        scored = [info for info in items if info.get("words")]
        paired = [s for s in scored if "ms" in s.get("vosk", {})]
        vosk = dict(reviewed=len(paired), primary_exact=sum(not s["errors"] for s in paired),
                    exact=sum(_words(s["vosk"]["text"]) == _words(s["reference"]) for s in paired),
                    candidates=sum(s["vosk"]["status"] == "candidate" for s in paired))
        return dict(enabled=bool(remaining), remaining=remaining, trial_seconds=trial, items=items,
                    vosk=vosk,
                    reviewed=len(scored), suggestions=_suggestions(scored),
                    exact=sum(not s["errors"] for s in scored),
                    errors=sum(s["errors"] for s in scored), words=sum(s["words"] for s in scored))

    def wav(self, item_id, *, boost=False):
        with self._lock:
            self._expire()
            item = self._samples.get(item_id)
            if not item:
                return None
            audio = item[1]
        if boost and audio:
            # Scale only a playback copy. Leave headroom and cap quiet clips at +24 dB.
            import numpy as np
            samples = np.frombuffer(audio, dtype="<i2").astype(np.float32)
            peak = float(np.max(np.abs(samples)))
            if 0 < peak < 26000:
                audio = (samples * min(16, 26000 / peak)).astype("<i2").tobytes()
        buf = io.BytesIO()
        with wave.open(buf, "wb") as stream:
            stream.setparams((1, 2, 16000, 0, "NONE", "NONE"))
            stream.writeframes(audio)
        return buf.getvalue()

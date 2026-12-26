"""Isolated Vosk worker, opt-in short command arbitration and debug observation."""
from script_bindings import BINDINGS, SECOND, SHORT, VARIANT
import asyncio
import json
from pathlib import Path
import re
import sys
import time

from fast_intents import LightFastPath
from named_devices import _MAIN_LIGHTS
from room_heating import CONTROL, heating_match
from italian_stt import Disagreement

CONFLICT = "[Audio poco chiaro]"


def _normalized(text):
    return " ".join(text.casefold().split()).rstrip(".!")


def short_form(text):
    """Compare an explicit light or radiator with a shortcut, without rewriting the transcript."""
    return re.sub(
        r"^(accendi|spegni|attiva|disattiva) (?:(?:la )?luce |(?:il )?(riscaldamento |termosifone ))"
        r"(?:(?:in|nel|nello|nella|di|del|dello|della) )?", r"\1 \2", _normalized(text))


def _supports(command, reading, commands):
    """Only whole phrases. Extra numbers, negations, clauses or qualifiers must survive."""
    reading = _normalized(reading)
    if command in ("accendi " + SECOND, "spegni " + SECOND) and re.fullmatch(
            rf"(?:accendi|spegni),? (?:in )?studio,? (?:{BINDINGS['second_name']}|{BINDINGS['second_variant']})", reading):
        reading = reading.replace(",", "")
    if reading == command:
        return True
    if not re.fullmatch(r"[a-zàèéìòù ]+", reading):
        return False
    verb, _, rest = reading.partition(" ")
    if verb in ("spendi", "speni", "spegnite", "spendite", "spendita"):
        verb = "spegni"
    if not command.startswith(verb + " "):
        return False
    rest = re.sub(r"^(?:il |lo |la |in )", "", rest)
    if rest == VARIANT or (rest == SHORT and verb+" "+rest not in commands):
        rest = SECOND
    if command == verb + " " + rest:
        return True
    if command == verb + " " + VARIANT and rest == SECOND:
        return True
    # Known Italian ASR errors can corroborate an explicit radiator command,
    # never supply a missing room or turn a light into a heating request.
    heater = re.fullmatch(r"(?:che il |per )?(?:musicone|musifone|termosicone) (.+)", rest)
    return bool(heater and command == verb + " termosifone " + heater[1])


def select_command(report, free, commands, *, supplemental=False, language="it"):
    """None keeps ordinary STT. A conflict is carried separately from executable text."""
    if free is None or not report:
        return None
    text = report.get("text", "")
    readings = free.readings if isinstance(free, Disagreement) else (free,)
    readings = [r for r in readings if r and r.strip()]
    if language == "en":
        # No phonetic substitution. Never drop a qualification from either view.
        normalized = [_normalized(r) for r in readings]
        if report.get("status") == "candidate" and text in commands:
            if not normalized or any(value != text for value in normalized):
                return CONFLICT
            if len(normalized) == 1 and isinstance(free, Disagreement) and not supplemental:
                return CONFLICT
            return text if report.get("confidence", 0) >= .95 else None
        if any(value in commands for value in normalized) and (
                (text in commands and text not in normalized)
                or re.search(r"\b(not|don't|never|cancel|if|when|later|minutes|and|or|except|without)\b", text)):
            return CONFLICT
        return None
    if isinstance(free, str) and short_form(free) == text and _normalized(free) != text:
        # A named lamp can differ from the preferred lamp of the room.
        return None
    if report.get("status") != "candidate":
        if (report.get("status") in ("outside", "extra", "uncertain")
                and any(short_form(r) in commands for r in readings)
                and (text in commands or re.search(
                    r"\b(non|annulla|no|se|quando|dopo|tra|fra|minuti|domani|oppure|e)\b", text))):
            return CONFLICT
        return None
    if text not in commands:
        return None
    if report.get("confidence", 0) < .95:
        if any(short_form(r) in commands and not _supports(text, r, commands) for r in readings):
            return CONFLICT
        return None
    # On a filtered retry with only one nonempty view, do not infer missing
    # words or use phonetic approximations. Require the complete Vosk phrase.
    if supplemental and isinstance(free, Disagreement) and len(readings) == 1:
        return text if _normalized(readings[0]) == text else CONFLICT
    if text.startswith("spegni ") and any(_normalized(r) == text for r in readings):
        readings = [text if _normalized(r) in {"segni " + text[7:], "spenni " + text[7:]} else r for r in readings]
    if not readings or not all(_supports(text, r, commands) for r in readings):
        return CONFLICT
    return text


def vocabulary(state, language="it"):
    """Match complete shortcuts against the current local routing tables."""
    if getattr(state, "home_profile", {}).get("active"):
        from home_profile import vocabulary as profile_vocabulary
        return profile_vocabulary(state.home_profile, language)
    if language == "en":
        from english_commands import vocabulary as english_vocabulary
        return english_vocabulary(state, LightFastPath())
    lights = set(_MAIN_LIGHTS) | {"fuori", "esterno", VARIANT}
    for entry in getattr(getattr(state, "overrides", None), "room_lights", {}).values():
        lights.update(entry.get("aliases", []))
    for tool in state.tools.values():
        for mapping in tool.name_map.values():
            lights.update(label for label, ids in mapping.items()
                          if len(ids) == 1 and ids[0].startswith("light."))
    heat = state.tools.get(CONTROL)
    rooms = set(heat.name_map["stanza"]) | {"camera", "salone"} if heat else set()
    matcher = LightFastPath()
    commands = set()

    def labels(names):
        for name in sorted(names):
            name = " ".join(name.casefold().split())
            if len(name) <= 64 and re.fullmatch(r"[a-zàèéìòù]+(?: [a-zàèéìòù]+){0,4}", name):
                yield name

    for name in labels(lights):
        for verb in ("accendi", "spegni"):
            command = f"{verb} {name}"
            match = matcher.recognize(state, command, "it")
            if match and match.target.startswith("light."):
                commands.add(command)
    for room in labels(rooms):
        for verb in ("accendi", "spegni", "attiva", "disattiva"):
            for noun in ("termosifone", "riscaldamento"):
                command = f"{verb} {noun} {room}"
                if heating_match(state, command, "it"):
                    commands.add(command)
    return sorted(commands)


class Decoder:
    """One optional isolated CPU worker. Never import native code in Hybrid."""
    def __init__(self, state, directory, language="it"):
        self.language = language
        self.state, self.directory = state, directory
        self.process = self.idle = self.revision = None
        self.keep_warm = False

    def _revision(self):
        state = self.state
        return (state.configuration_revision, id(state.tools), id(state.geometry),
                id(state.hass_info), id(state.overrides))

    async def probe(self):
        # A separate event loop in the admin thread must not use the live pipes.
        temporary = Decoder(self.state, self.directory, self.language)
        try:
            async with asyncio.timeout(6):
                result = await temporary(bytes(32000))
            if result.get("status") != "empty":
                raise ValueError("Unexpected silence test")
            return {key: result[key] for key in ("phrases", "excluded", "ms")}
        finally:
            await temporary.close()

    async def close(self):
        if self.idle:
            self.idle.cancel()
            self.idle = None
        proc, self.process = self.process, None
        if proc:
            if proc.returncode is None:
                try:
                    proc.kill()
                except ProcessLookupError:
                    pass
            await proc.wait()

    async def __call__(self, audio):
        if self.idle:
            self.idle.cancel()
        try:
            revision = self._revision()
            if revision != self.revision:
                self.commands = await asyncio.to_thread(vocabulary, self.state, self.language)
                self.revision = revision
            if not self.commands or len(self.commands) > 1024:
                return dict(status="unavailable")
            if not self.process or self.process.returncode is not None:
                self.process = await asyncio.create_subprocess_exec(
                    sys.executable, "-I", "-B", str(Path(__file__).with_name("vosk_worker.py")),
                    str(self.directory.resolve()), self.language, stdin=asyncio.subprocess.PIPE,
                    stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL,
                    env={"OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1",
                         "VOSK_ROOM_VARIANT": BINDINGS["second_variant"]})
            proc = self.process
            proc.stdin.write(json.dumps([len(audio), self.commands]).encode()+b"\n"+audio)
            await proc.stdin.drain()
            result = json.loads(await proc.stdout.readline())
            if self._revision() != revision:
                return dict(status="changed")
            return result
        except BaseException:
            await self.close()
            raise
        finally:
            if self.process and not self.keep_warm:
                self.idle = asyncio.get_running_loop().call_later(
                    60, lambda: asyncio.create_task(self.close()))


class Observer:
    """No backlog of audio if a previous comparison is still running."""
    def __init__(self, predict):
        self.predict = predict
        self.task = None

    async def warm(self):
        """Only for active mode. Prime the worker before accepting voice requests."""
        self.predict.keep_warm = True
        return await self._predict(bytes(32000))

    def begin(self, audio):
        if self.task and not self.task.done():
            return None
        self.task = asyncio.create_task(self._predict(audio))
        return self.task

    def submit(self, debug, item_id, audio):
        if self.task and not self.task.done():
            debug.set_vosk(item_id, {"status": "busy"})
            return
        debug.set_vosk(item_id, {"status": "pending"})
        self.task = asyncio.create_task(self._run(debug, item_id, audio))

    async def _predict(self, audio):
        start = time.monotonic()
        try:
            async with asyncio.timeout(6):
                result = await self.predict(audio)
            result["elapsed_ms"] = round(1000*(time.monotonic()-start))
        except Exception:
            result = {"status": "error"}
        return result

    async def _run(self, debug, item_id, audio):
        debug.set_vosk(item_id, await self._predict(audio))

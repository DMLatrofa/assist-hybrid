"""Constrain a second transcription to the same single direct control."""
from dataclasses import dataclass
import re

from profile_commands import clean, noun, resolve, Unclear


@dataclass(frozen=True)
class Request:
    verb: str
    role: str
    target: str = ""
    name: str = ""

    def exact_target(self, rows):
        return any(row["id"] == self.target and self.name in row["names"] for row in rows)


def _truncated(value, name):
    # A missing character or a clipped ending can veto a different room.
    # Neither is a valid name for dispatch.
    if len(value) < 4:
        return False
    if name.startswith(value) and 0 < len(name) - len(value) <= 2:
        return True
    return len(name) == len(value) + 1 and any(
        name[:i] + name[i + 1:] == value for i in range(len(name)))


def _extend(rows, text, lang, prior, *, exact):
    text = clean(text)
    if not text or re.search(
            r"\b(non|no|mai|not|never|don't|except|tranne|senza|unless|e|ed|and|tutt[ieo]|all|everything)\b|[%,;\d]",
            text):
        raise Unclear
    pattern = r"((?:turn|switch) (?:on|off)) (.+)" if lang == "en" else r"(accendi|spegni) (.+)"
    command = re.fullmatch(pattern, text)
    if command:
        verb = "on" if command[1].endswith(" on") or command[1] == "accendi" else "off"
        value = noun(command[2])
    elif prior:
        verb, value = prior.verb, noun(text)
    else:
        raise Unclear
    device = re.fullmatch(r"(luce|lampada|light|radiator|heating|termosifone|riscaldamento)(?: (.+))?", value)
    if device:
        role = "lights" if device[1] in ("luce", "lampada", "light") else "heat"
        value = noun(device[2] or "")
    elif value.endswith(" light"):
        role, value = "lights", value[:-6]
    else:
        role = prior.role if prior and not command else "lights"
    if prior and (verb, role) != (prior.verb, prior.role):
        raise Unclear
    if not value:
        if prior or not command or not device:
            raise Unclear
        return Request(verb, role)
    names = [(row["id"], name) for row in rows if row["role"] == role for name in row["names"]]
    matches = {key for key, name in names if value == name}
    if not matches and not exact:
        matches = {key for key, name in names if _truncated(value, name)}
    if len(matches) != 1:
        raise Unclear
    target = matches.pop()
    if prior and prior.target and target != prior.target:
        raise Unclear
    return Request(verb, role, target, value)


def evidence(rows, text, lang, doubt, prior=None):
    """Require every nonempty reading of the first command and its clarification to agree."""
    readings = [v for v in doubt.readings if v] if doubt else [text]
    result = prior
    try:
        for reading in readings:
            candidate = _extend(rows, reading, lang, prior, exact=False)
            if result and (candidate.verb != result.verb or candidate.role != result.role or
                           result.target and candidate.target and candidate.target != result.target):
                return None
            if candidate.target or not result:
                result = candidate
    except Unclear:
        return None
    return result if readings else None


def verified_command(rows, lang, local, corrected):
    """Build a command only from exact corrected names. Recheck the real planner's route."""
    first = _extend(rows, corrected[0], lang, None, exact=True)
    pair = _extend(rows, corrected[1], lang, first, exact=True)
    if not local.target or (local.verb, local.role, local.target) != (pair.verb, pair.role, pair.target):
        raise Unclear
    if lang == "en":
        verb, device = "turn " + pair.verb, "light" if pair.role == "lights" else "radiator"
    else:
        verb = "accendi" if pair.verb == "on" else "spegni"
        device = "luce" if pair.role == "lights" else "termosifone"
    command = f"{verb} {device} {pair.name}"
    actions = resolve(rows, command, lang)
    if (len(actions) != 1 or actions[0].row["id"] != pair.target or actions[0].options
            or actions[0].verb != pair.verb or actions[0].row["role"] != pair.role):
        raise Unclear
    return command

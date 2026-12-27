"""Constrain a second transcription to the same single direct control."""
from dataclasses import dataclass
import re

from action_validation import missing_letter
from profile_commands import clean, noun_forms, resolve, Unclear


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
    return missing_letter(value, name)


def _extend(rows, text, lang, prior, *, exact, room_only=False):
    text = clean(text)
    if not text or (not room_only and re.search(r"\d", text)) or re.search(
            r"\b(non|no|mai|not|never|don't|except|tranne|senza|unless|e|ed|and|tutt[ieo]|all|everything)\b|[%,;]", text):
        raise Unclear
    pattern = (r"((?:turn|switch) (?:on|off)) (.+)" if lang == "en" else
               r"(accendi|attiva|spegni|disattiva) (.+)")
    command = re.fullmatch(pattern, text)
    if command:
        if room_only:
            raise Unclear
        verb = "on" if command[1].endswith(" on") or command[1] in ("accendi", "attiva") else "off"
        spoken = command[2]
    elif prior:
        verb, spoken = prior.verb, text
    else:
        raise Unclear
    outer = noun_forms(spoken)
    literal = value = outer[-1]
    forms = set(outer)
    device = re.fullmatch(r"(luce|lampada|light|radiator|heating|termosifone|riscaldamento)(?: (.+))?", value)
    if device:
        role = "lights" if device[1] in ("luce", "lampada", "light") else "heat"
        inner = noun_forms(device[2] or "")
        forms.update(inner)
        value = inner[-1]
    elif value.endswith(" light"):
        forms.update(form.removesuffix(" light") for form in outer)
        role, value = "lights", value.removesuffix(" light")
    else:
        role = prior.role if prior and not command else "lights"
    if room_only and prior and role != prior.role:
        # A room may literally be called "heating room". Keep the requested
        # device type only if the other interpretation has no configured owner.
        if any(row["role"] == role and forms.intersection(row["names"]) for row in rows):
            raise Unclear
        role, value = prior.role, literal
    if prior and (verb, role) != (prior.verb, prior.role):
        raise Unclear
    if not value and not room_only:
        if prior or not command or not device:
            raise Unclear
        return Request(verb, role)
    names = [(row["id"], name) for row in rows if row["role"] == role for name in row["names"]]
    matches = {key for key, name in names if value == name}
    if room_only and not matches:
        # A local, literal name can include the device noun, e.g. "Lampada 2".
        value = literal
        matches = {key for key, name in names if value == name}
    if not matches and not exact:
        matches = {key for key, name in names if _truncated(value, name)}
    if len(matches) != 1:
        raise Unclear
    target = matches.pop()
    # Articles, prepositions and device nouns can be part of a different alias.
    if any(form == name or (not exact and _truncated(form, name))
            for form in forms - {value}
            for row in rows if row["id"] != target and row["role"] in ("lights", "heat")
            for name in row["names"]):
        raise Unclear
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


def conflicting_repeat(rows, text, lang, prior):
    """Check all forms the direct planner accepts, including numbered device names."""
    try:
        actions = resolve(rows, clean(text), lang)
    except Unclear:
        repeat = evidence(rows, text, lang, None)
        if not repeat or not repeat.target:
            return False
    else:
        if len(actions) != 1 or actions[0].options:
            return False
        action = actions[0]
        repeat = Request(action.verb, action.row["role"], action.row["id"])
    return (repeat.target != prior.target and
            (repeat.verb, repeat.role) == (prior.verb, prior.role))


def verified_command(rows, lang, local, corrected):
    """Build a command only from exact corrected names. Recheck the real planner's route."""
    first = _extend(rows, corrected[0], lang, None, exact=True)
    pair = _extend(rows, corrected[1], lang, first, exact=True)
    if not local.target or (local.verb, local.role, local.target) != (pair.verb, pair.role, pair.target):
        raise Unclear
    return _command(rows, lang, pair)


def room_answer(rows, lang, question, text):
    """Only combine an exact room answer with the prompt. Leave new commands alone."""
    try:
        first = _extend(rows, question, lang, None, exact=True)
        pair = _extend(rows, text, lang, first, exact=True, room_only=True)
        return _command(rows, lang, pair)
    except Unclear:
        return text


def _command(rows, lang, pair):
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

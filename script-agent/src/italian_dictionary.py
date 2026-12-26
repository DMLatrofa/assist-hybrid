"""Resolve equivalent Italian readings or ask before applying a suspected correction."""
from dataclasses import dataclass
import re

from action_validation import catalog_aliases, resolve_mentions, uncertain_command, validate_proposals, words
from fast_intents import FastMatch, _single_light
from named_devices import _MAIN_LIGHTS
import room_heating as heating

# Entire forms, not substring replacements. "Spedila" is a valid unrelated verb.
_PRONOUNS = {"spenila", "spegila", "spelli là"}
_VERBS = {"asciani": "accendi", "spini": "spegni", "speni": "spegni", "spinny": "spegni"}
_PHRASES = {"asciò in iscrivania": ("accendi", "scrivania")}
_CANCEL = re.compile(r"ann?olla[.!]?", re.I)


def is_cancel(text, language):
    return _italian(language) and bool(_CANCEL.fullmatch(text.strip()))


def _italian(language):
    return (language or "").lower().replace("_", "-").split("-")[0] == "it"


_ROOM_LIGHT_READING = re.compile(
    r"(accendi|spegni|speni) (?:(?:il|lo|la|in) )?([^\W\d_]+(?: [^\W\d_]+)*)"
)


def agreed_room_light(state, path, readings, language):
    """Resolve equivalent readings of a complete shortcut for the same room light."""
    if not _italian(language) or len(readings) != 2:
        return None
    phrases = [" ".join(reading.casefold().split()) for reading in readings]
    if all(phrase.endswith("?") for phrase in phrases):
        return None
    parsed = [_ROOM_LIGHT_READING.fullmatch(phrase.removesuffix("?").rstrip(".!"))
              for phrase in phrases]
    if not all(parsed):
        return None
    (first_verb, room), (second_verb, second_room) = (match.groups() for match in parsed)
    if room != second_room or room not in _MAIN_LIGHTS:
        return None
    verbs = {first_verb, second_verb}
    if verbs == {"accendi"}:
        verb = "accendi"
    elif "spegni" in verbs and verbs <= {"spegni", "speni"}:
        verb = "spegni"
    else:
        return None
    command = f"{verb} {room}"
    names = catalog_aliases(state)
    if any(tuple(words(phrase)) in names or uncertain_command(phrase.removesuffix("?"))
           for phrase in phrases):
        return None
    match = path.recognize(state, command, language)
    if not match or match.target != _MAIN_LIGHTS[room][3]:
        return None
    for phrase in phrases:
        original = path.recognize(state, phrase.removesuffix("?"), language)
        if original and (original.target, original.proposal) != (match.target, match.proposal):
            return None
    return command


def agreed_heating(state, readings, language, satellite):
    if not _italian(language) or len(readings) != 2:
        return None
    phrases = [" ".join(reading.casefold().split()) for reading in readings]
    if all(phrase.endswith("?") for phrase in phrases):
        return None
    commands = [phrase.removesuffix("?") for phrase in phrases]
    if not any(command.startswith(("spegni ", "accendi ")) for command in commands):
        return None
    commands = [re.sub(r"^speni ", "spegni ", command) for command in commands]
    # Keep explicit rooms separate from references to the satellite's room.
    if all(heating.radiator_only(command) for command in commands):
        matches = [heating.satellite_heating_match(state, command, language, satellite)
                   for command in commands]
    else:
        matches = [heating.heating_match(state, command, language) for command in commands]
    first, second = matches
    if not first or not second or (first.target, first.proposal) != (second.target, second.proposal):
        return None
    for match in matches:
        calls, issues = validate_proposals(state, match.text, [match.proposal], satellite)
        if issues or len(calls) != 1:
            return None
    return first.text


def uncertain_pronoun(state, text, language):
    return (_italian(language) and text.casefold().strip().removesuffix(".").removesuffix("!")
            in _PRONOUNS and not resolve_mentions(state, text)[0])


@dataclass(frozen=True)
class Suggestion:
    # None means that a room must be supplied before we can even ask for consent.
    match: FastMatch | None
    question: str


def off_question(state, path, room_text, language, satellite):
    """Propose one verified primary lamp, preserving the original room qualifier."""
    if not _italian(language) or uncertain_command(room_text):
        return None
    phrase = " ".join(room_text.casefold().split()).rstrip(".!")
    room = re.sub(r"^(?:lo|la|il|in) ", "", phrase)
    if room not in _MAIN_LIGHTS:
        return None
    match = path.recognize(state, f"spegni {phrase}", language)
    if not match or match.target != _MAIN_LIGHTS[room][3]:
        return None
    calls, issues = validate_proposals(state, match.text, [match.proposal], satellite)
    if issues or len(calls) != 1:
        return None
    return Suggestion(match, f"Vuoi spegnere la luce in {room}?")


def disputed_light_question(state, path, readings, language, satellite):
    """Ask about a narrowly misheard verb only when the rest is identical."""
    if not _italian(language) or len(readings) != 2:
        return None
    parts = [re.fullmatch(r"(spegni|spend|spendi) ([a-z ]+)[.!]?",
                          " ".join(t.casefold().split())) for t in readings]
    if not all(parts) or parts[0][2] != parts[1][2]:
        return None
    verbs = {v[1] for v in parts}
    if len(verbs) != 2 or "spegni" not in verbs:
        return None
    if any(start == 0 for t in readings for start, _, _ in resolve_mentions(state, t)[0]):
        return None
    phrase = parts[0][2]
    if phrase in ("luce", "la luce"):
        return Suggestion(None, "In quale stanza vuoi spegnere la luce?")
    return off_question(state, path, phrase, language, satellite)


def heating_hint(text):
    """A possible question only. Never feed this correction to the execution path."""
    match = re.fullmatch(
        r"(?:spendi|spende) (?:il )?(termosifone|termosicone|riscaldamento) "
        r"(?:(?:in|di|del|dello|della|dal|dallo|dalla) )?([a-zàèéìòù ]+)[.!]?",
        " ".join(text.casefold().split()))
    if match:
        device = "riscaldamento" if match[1] == "riscaldamento" else "termosifone"
        return f"spegni {device} {match[2]}"
    return None


def suggest_heating(state, text, language):
    """Only suggest a complete, explicitly located room control for a misheard phrase."""
    if not _italian(language) or uncertain_command(text):
        return None
    clean = " ".join(text.casefold().split())
    candidate = re.fullmatch(
        r"(?:(?:speni|spegnite) (?:il )?(termosifone|riscaldamento)|"
        r"(?:spegni|spegnite) (?:l['’]omosifone|(?:il )?ternosifone)) ([\w ]+)[.!]?", clean)
    verb = "spegni"
    if hint := heating_hint(clean):
        _, noun, room = hint.split(" ", 2)
    elif candidate:
        noun, room = candidate.groups()
    else:
        # Keep these confusions limited to whole verb + noun + room phrases.
        # In particular, "musica" and a bare "spendi" never name heating.
        heard = re.fullmatch(
            r"(accendi|accendite|spegni|spegnite|spegnete|spendite|spenditi|spegnita|spegniti) "
            r"(?:il )?(?:musicone|musifone|termosicone) ([\w ]+)[.!]?", clean)
        if not heard:
            return None
        if heard[1] in ("accendi", "accendite"):
            verb = "accendi"
        noun, room = "termosifone", heard[2]
    match = heating.heating_match(state, f"{verb} {noun or 'termosifone'} {room}", language)
    if not match:
        return None
    mentions, tokens = resolve_mentions(state, text)
    for start, end, ids in mentions:
        if ids == {"switch.riscaldamento"} and tokens[start:end] == ["riscaldamento"]:
            continue
        if ids != {match.target}:
            return None
    name = match.proposal[1]["stanza"]
    action = "accendere" if verb == "accendi" else "spegnere"
    return Suggestion(match, f"Vuoi {action} il riscaldamento in {name}?")


def disputed_heating_suggestion(state, readings, language, satellite):
    """All available readings must support the question. None authorizes a call."""
    if len(readings) != 2 or not _italian(language):
        return None
    if not all(readings):
        text = readings[0] or readings[1]
        if not heating_hint(text):
            return None
        readings = (text,)
    suggestions = [suggest_heating(state, text, language) for text in readings]
    question = next((s for s in suggestions if s), None)
    if not question:
        return None
    for text, suggestion in zip(readings, suggestions):
        match = suggestion.match if suggestion else heating.heating_match(state, text, language)
        if (not match or match.target != question.match.target
                or match.proposal != question.match.proposal):
            return None
        calls, issues = validate_proposals(state, match.text, [match.proposal], satellite)
        if issues or len(calls) != 1:
            return None
    return question


def suggest_light(state, path, text, language, previous=None):
    """Match one exact catalog label or a just-mentioned light. No execution."""
    if not _italian(language) or uncertain_command(text):
        return None
    clean = " ".join(text.casefold().split())
    if not re.fullmatch(r"[\w ]+[.!]?", clean):
        return None
    clean = clean.rstrip(".!")
    if clean.startswith("spendi "):
        room = clean.removeprefix("spendi ")
        if any(start == 0 for start, _, _ in resolve_mentions(state, clean)[0]):
            return None
        # A misheard article must not shadow a real label.
        if room.startswith(("il ", "lo ", "la ")):
            if tuple(words(room)) in catalog_aliases(state):
                return None
            room = room.split(" ", 1)[1]
        if room not in _MAIN_LIGHTS:
            return None
        match = path.recognize(state, f"spegni {room}", language)
        if not match or match.target != _MAIN_LIGHTS[room][3]:
            return None
        return Suggestion(match, f"Vuoi spegnere la luce in {room}?")
    if clean in _PRONOUNS:
        if not previous or len(previous.targets) != 1:
            return None
        verb = "spegni"
        # Preserve the actual spoken label, rather than picking a shorter ID.
        label = re.fullmatch(r"(?:accendi|spegni) (.+)", previous.command.casefold())
        if not label:
            return None
        alias = label[1]
    elif clean in _PHRASES:
        # A registered name anywhere in the original phrase takes priority.
        if resolve_mentions(state, text)[0]:
            return None
        verb, alias = _PHRASES[clean]
    else:
        first, _, alias = clean.partition(" ")
        verb = _VERBS.get(first)
        if not verb and first.startswith("speni") and not alias:
            verb, alias = "spegni", first[5:]
        if not verb or not alias:
            return None

    names = catalog_aliases(state)
    if tuple(words(clean)) in names or " e " in alias or len(alias) > 64:
        return None
    ids = names.get(tuple(words(alias)), set())
    if len(ids) != 1:
        return None
    target = next(iter(ids))
    if not _single_light(state, target) or (clean in _PRONOUNS and previous.targets != (target,)):
        return None
    match = path.recognize(state, f"{verb} {alias}", language)
    if not match or match.target != target:
        return None
    action = "accendere" if verb == "accendi" else "spegnere"
    return Suggestion(match, f"Vuoi {action} la luce «{alias}»?")

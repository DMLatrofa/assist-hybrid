"""Ask about an unregistered Italian spelling without creating an alias."""
from dataclasses import dataclass
import re

from action_validation import catalog_aliases, uncertain_command, words
from fast_intents import FastMatch
from fast_temperature import recognize_temperature


_REQUEST = re.compile(
    r"(?P<prefix>(?:accendi|spegni) la luce in |"
    r"(?:metti|mettiamo|imposta) (?:(?:lo|la|il|la temperatura dello) )?)"
    r"(?P<base>[a-zàèéìòù]+),? (?P<extra>[a-zàèéìòù]{3,})"
    r"(?P<suffix> a [\w.,]+ gradi)?[.!]?"
)


@dataclass(frozen=True)
class RoomChoice:
    names: tuple[str, str]
    matches: tuple[FastMatch, FastMatch]
    unresolved_name: str

    def question(self):
        return (f"Quale stanza? Di’ «la prima stanza» per {self.names[0]} "
                f"o «la seconda stanza» per {self.names[1]}.")

    def select(self, text):
        answer = " ".join(text.casefold().split()).removesuffix(".").removesuffix("!")
        # A repeated short name may itself be a truncated recognition.
        for ordinal, match in zip(("la prima", "la seconda"), self.matches):
            if answer in (ordinal, ordinal + " stanza"):
                return match
        return None

    def repeats_name(self, text):
        answer = words(text)
        if answer[:1] in (["lo"], ["la"], ["il"]):
            answer = answer[1:]
        return " ".join(answer) == self.unresolved_name

    def contains_unresolved_name(self, text):
        phrase = _REQUEST.fullmatch(" ".join(text.casefold().split()))
        if phrase:
            return f"{phrase['base']} {phrase['extra']}" == self.unresolved_name
        return self.repeats_name(text)


def complete_temperature(pending, answer):
    """Only join a bare pending temperature with a short two-word room."""
    amount = re.fullmatch(r"imposta ([\w.,]+ gradi)", pending or "")
    room = re.fullmatch(r"(?:(?:lo|la|il) )?([a-zàèéìòù]+,? [a-zàèéìòù]+)[.!]?",
                        " ".join(answer.casefold().split()))
    if amount and room:
        return f"imposta {room[1]} a {amount[1]}"
    return None


def room_choice(state, text, language, light_path):
    """Offer two validated candidates only when the spelling has no exact owner."""
    phrase = _REQUEST.fullmatch(" ".join(text.casefold().split()))
    if not phrase or uncertain_command(text):
        return None
    base, extra = phrase["base"], phrase["extra"]
    aliases = catalog_aliases(state)
    if (base, extra) in aliases or (extra,) in aliases:
        return None
    options = ((base,), (base, "h" + extra))
    if not all(len(aliases.get(label, ())) == 1 for label in options):
        return None
    matches, names = [], []
    for label in options:
        target = next(iter(aliases[label]))
        info = getattr(state, "hass_info", None)
        if not info or target not in info.areas:
            return None
        name = " ".join(label)
        command = phrase["prefix"] + name + (phrase["suffix"] or "")
        if phrase["suffix"]:
            match = recognize_temperature(state, command, language)
        else:
            match = light_path.recognize(state, command, language)
        if not match:
            return None
        if match.target != target:
            lamp = info.entities.get(match.target)
            if phrase["suffix"] or not lamp or lamp.domain != "light" or lamp.area_id != target:
                return None
        matches.append(match)
        names.append(name.title())
    if matches[0].target == matches[1].target:
        return None
    return RoomChoice(tuple(names), tuple(matches), f"{base} {extra}")

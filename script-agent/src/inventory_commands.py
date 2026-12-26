"""Deterministic selectors for a single follow-up or an explicit household request."""
from dataclasses import dataclass
import re

import room_heating as heating
import room_lights
from named_devices import _MAIN_LIGHTS


@dataclass(frozen=True)
class Listing:
    scope: tuple
    expires: float
    lang: str
    kind: str
    items: tuple


@dataclass(frozen=True)
class Request:
    kind: str
    action: str = "off"
    rooms: tuple = ()
    reference: str = ""
    singular_radiator: bool = False


def language_id(language):
    return (language or "").lower().replace("_", "-").split("-")[0]


def parse(text, language, *, max_rooms=len(heating.ROOMS)):
    lang = language_id(language)
    line = " ".join(text.casefold().split()).rstrip(".!")
    invalid = Request("invalid")
    singular = False
    if lang == "it":
        line = re.sub(r"^per favore,? |,? per favore$", "", line)
        if line == "spegni tutto":
            return Request("both")
        if re.fullmatch(r"spegni (?:tutte (?:le )?luci|le luci (?:ovunque|in tutte le stanze))", line):
            return Request("lights")
        if re.fullmatch(r"(?:spegni|disattiva) (?:(?:il )?riscaldamento|tutti (?:i )?(?:termosifoni|radiatori|caloriferi))", line):
            return Request("heat")
        if re.fullmatch(r"(?:accendi|attiva) tutti (?:i )?(?:termosifoni|radiatori|caloriferi)", line):
            return Request("heat", "on")
        follow = re.fullmatch(r"(?:spegnil([ei])(?: tutt\1)?|spegni tutt([ei]))", line)
        if follow:
            return Request("follow", reference="lights" if "e" in follow.groups() else "heat")
        one = re.fullmatch(r"spegni (?:solo )?quell([ao]) (?:di|del|della|dello|in|nel|nello|nella|al|alla|allo) (.+)", line)
        if one:
            return Request("follow", rooms=(one[2],), reference="lights" if one[1] == "a" else "heat")
        if re.match(r"^(?:spegnil[ei]\b|spegni (?:solo )?(?:quell[ao]|tutt[oei])\b)", line):
            return invalid
        # Italian ASR may split the noun or put a pause before the room list.
        # Keep the verb exact. Never infer on/off from a similar-sounding word.
        heat = re.fullmatch(
            r"(accendi|spegni|attiva|disattiva) "
            r"(?:(?:il |i )?(?:riscaldamento|termo[ -]?sifoni|radiatori|caloriferi)"
            r"|(?:il |i )?(?P<singular>termo[ -]?sifone)"
            r"|il (?:ri )?scaldamento(?= .+ ed? .+)),? (?P<tail>.+)", line)
        if not heat:
            return None
        action = "on" if heat[1] in ("accendi", "attiva") else "off"
        tail = heat["tail"]
        singular = bool(heat["singular"])
        if tail in ("ovunque", "dappertutto", "in tutte le stanze", "in tutta la casa", "in tutta casa"):
            return invalid if singular else Request("heat", action)
        if re.match(r"^(ovunque|dappertutto|in tutt)", tail):
            return invalid
        if not re.search(r",| ed? ", tail) or re.search(r"\b(?:spegni|accendi|attiva|disattiva|imposta|metti|regola)\b", tail):
            return None
        parts = re.split(r",\s*(?:ed? )?| ed? ", tail)
        rooms = tuple(re.sub(r"^(?:(?:in|nel|nello|nella|di|del|dello|della|al|alla) )?(?:(?:il|lo|la) )?", "", p)
                      for p in parts)
    elif lang == "en":
        line = re.sub(r"^please |,? please$", "", line)
        if re.fullmatch(r"(turn|switch) (off everything|everything off)", line):
            return Request("both")
        if re.fullmatch(r"(turn|switch) (off (?:all of )?them(?: all)?|them(?: all)? off)", line):
            return Request("follow")
        one = re.fullmatch(r"(?:turn|switch) off (?:(?:only|just) )?the one in (?:the )?(.+)", line)
        if one:
            return Request("follow", rooms=(one[1],))
        if re.fullmatch(r"(turn|switch) off all (the )?lights", line):
            return Request("lights")
        if re.fullmatch(r"(turn|switch) off (?:(?:the )?heating|all (?:the )?radiators)", line):
            return Request("heat")
        if re.fullmatch(r"(turn|switch) on all (the )?radiators", line):
            return Request("heat", "on")
        heat = re.fullmatch(r"(?:turn|switch) (on|off) (?:the )?(?:heating|radiators) (.+)", line)
        if not heat:
            return invalid if re.match(r"(turn|switch) off (them|everything|all)\b", line) else None
        action, tail = heat.groups()
        if tail in ("everywhere", "in every room", "in all rooms", "in all the rooms"):
            return Request("heat", action)
        if not re.search(r",| and ", tail):
            return None
        rooms = tuple(re.sub(r"^(?:in )?(?:the )?", "", p) for p in re.split(r",\s*(?:and )?| and ", tail))
    else:
        return None
    if not 2 <= len(rooms) <= max_rooms or not all(rooms):
        return invalid
    return Request("heat", action, rooms, singular_radiator=singular)


def room_ids(state, label):
    """Match complete names only, never partial matches between similar rooms."""
    ids = {key for key, area in state.hass_info.areas.items()
           if label in (area.name.casefold(), key.replace("_", " "))}
    if label in ("salone", "camera"):
        ids.add(_MAIN_LIGHTS[label][2])
    english = {"study": "studio", "bedroom": "camera_da_letto", "living room": "soggiorno",
               "bathroom": "bagno", "hallway": "corridoio", "kitchen": "cucina"}
    if label in english:
        ids.add(english[label])
    return ids


def resolve_rooms(state, tool, label, offered):
    """Preserve exact room names when a transcript omits commas before the final 'and'."""
    def matches(name):
        ids = room_ids(state, name)
        ids.update(room for key, targets in tool.name_map.get("stanza", {}).items()
                   if key.casefold() == name for room in targets)
        return ids

    def unique(name):
        ids = matches(name)
        return tuple(ids) if len(ids) == 1 and ids <= offered else ()

    if matches(label):
        return unique(label)
    # A dropped final vowel must never override a real name in the catalog.
    if label == "corridoi" and "corridoio" in offered:
        from action_validation import catalog_aliases
        if ("corridoi",) in catalog_aliases(state):
            return ()
        if any(area != "corridoio" and obj.name.casefold().startswith("corridoi")
               for area, obj in state.hass_info.areas.items()):
            return ()
        return unique("corridoio")
    tokens = label.split()
    if len(tokens) > 16:
        return ()
    paths = {0: [()]}
    for end in range(1, len(tokens) + 1):
        ways = []
        for start, prefixes in paths.items():
            room = unique(" ".join(tokens[start:end]))
            if room:
                ways.extend(prefix + room for prefix in prefixes)
        paths[end] = ways[:2]
    choices = paths[len(tokens)]
    return choices[0] if len(choices) == 1 else ()


def select(state, items, label, lights):
    rooms = room_ids(state, label)
    matches = []
    for item in items:
        names = {item.name.casefold()}
        if lights:
            names.update(alias for alias, rule in _MAIN_LIGHTS.items()
                         if rule[3] == item.key and alias not in ("camera", "salone"))
            for entry in getattr(getattr(state, "overrides", None), "room_lights", {}).values():
                if entry.get("target") == item.key:
                    names.update(entry.get("aliases", ()))
        if item.area in rooms or label in names:
            matches.append(item)
    return tuple(matches) if len(matches) == 1 and len(rooms) <= 1 else ()


def light_names(state, target):
    """Only try deterministic individual routes. The caller must verify the exact ID."""
    if target == room_lights._OUTSIDE:
        yield "luce fuori"
    for alias, (_, _, _, key, _) in _MAIN_LIGHTS.items():
        if target == key:
            yield alias
            yield "luce " + alias
    for entry in getattr(getattr(state, "overrides", None), "room_lights", {}).values():
        if entry.get("target") == target:
            yield from entry.get("aliases", ())



def response(items, rooms, state, lang, action):
    """Use short phrases for long lists. Report room control, not physical heat."""
    from status_queries import _join
    en = lang == "en"
    preview, verified = [], []
    if items:
        names = _join([item.name for item in items], en)
        preview.append(("turn off " if en else "spegni ") + names)
        verified.append(("I turned off " if en else "Ho spento ") + names)
    if rooms:
        names = _join([state.hass_info.areas[room].name for room in rooms], en)
        if en:
            preview.append(f"turn {action} heating in {names}")
            verified.append(f"I turned {action} heating control in {names}")
        else:
            verb, past = ("attiva", "attivato") if action == "on" else ("disattiva", "disattivato")
            preview.append(f"{verb} il riscaldamento in {names}")
            verified.append(f"Ho {past} il controllo del riscaldamento in {names}")
    command = (" and " if en else " e ").join(preview)
    success = ". ".join(verified) + "."
    uncertain = (f"Home Assistant accepted the request to {command}. I couldn't verify the final state."
                 if en else f"Home Assistant ha accettato «{command}». Stato finale non verificato.")
    return command, success, uncertain

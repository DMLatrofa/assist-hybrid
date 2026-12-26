"""Exact English routes shared by the coordinator and Vosk's limited vocabulary."""
import re

import room_lights
from room_heating import CONTROL, heating_match

_PREFIX = r"(?:turn|switch) (on|off) (?:the )?"
_ROOM = r"([a-z]+(?: [a-z]+)*?)"
_LIGHT = re.compile(_PREFIX + _ROOM + r"(?: light)?[.!]?")
_HEAT = re.compile(_PREFIX + r"(heating|radiator) in (?:the )?" + _ROOM + r"[.!]?")
_FORBIDDEN = set("and or then except not never if unless without turn switch when after later".split())


def resolve(state, matcher, text):
    """Return whether a shortcut was requested and its single validated route."""
    clean = " ".join(text.casefold().split())
    heat = _HEAT.fullmatch(clean)
    request = heat or _LIGHT.fullmatch(clean)
    if not request:
        return False, None
    room = request.groups()[-1]
    if set(room.split()) & _FORBIDDEN:
        return True, None
    verb = "accendi" if request[1] == "on" else "spegni"
    if heat:
        noun = "termosifone" if heat[2] == "radiator" else "riscaldamento"
        return True, heating_match(state, f"{verb} {noun} in {room}", "it")
    if set(room.split()) & {"heating", "radiator", "heater", "thermostat"}:
        return True, None
    command = f"{verb} {room}"
    configured, route = room_lights.match(state, command, exact_name=room)
    if not configured or not route:
        return configured, None
    match = matcher.recognize(state, command, "it")
    return True, match if match and match.target == route.target else None


def vocabulary(state, matcher):
    """Use only the current catalog. Vosk must never invent a room or target."""
    names = {alias for entry in getattr(getattr(state, "overrides", None), "room_lights", {}).values()
             if isinstance(entry, dict) for alias in entry.get("aliases", []) if isinstance(alias, str)}
    heat = state.tools.get(CONTROL)
    rooms = heat.name_map.get("stanza", {}) if heat else {}
    phrases = set()
    for name in sorted(names | set(rooms)):
        label = " ".join(name.casefold().split())
        if len(label) > 64 or not re.fullmatch(r"[a-z]+(?: [a-z]+){0,4}", label):
            continue
        targets = []
        if name in names:
            targets += [label, f"the {label} light"]
        if name in rooms:
            targets += [f"the heating in the {label}", f"the radiator in the {label}"]
        for target in targets:
            for action in ("on", "off"):
                phrase = f"turn {action} {target}"
                _, match = resolve(state, matcher, phrase)
                if match and (match.target.startswith("light.") or match.proposal[0] == CONTROL):
                    phrases.add(phrase)
    return sorted(phrases)

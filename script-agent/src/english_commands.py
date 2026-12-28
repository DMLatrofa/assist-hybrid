"""Exact English routes shared by the coordinator and Vosk's limited vocabulary."""
import re

import light_levels
import room_lights
from action_validation import catalog_aliases
from fast_temperature import recognize_temperature
from named_devices import _MAIN_LIGHTS, _STUDIO_LIGHT
from room_heating import CONTROL, heating_match

_PREFIX = r"(?:turn|switch) (on|off) (?:the )?"
_ROOM = r"([a-z]+(?: [a-z]+)*?)"
_LIGHT = re.compile(_PREFIX + _ROOM + r"[.!]?")
_FORBIDDEN = set("and or then except not never if unless without turn switch when after later".split())


def _unambiguous(state, label, target):
    return not (catalog_aliases(state).get(tuple(label.split()), set()) - {target})


def _lamp(state, matcher, verb, room):
    command = f"{verb} {room}"
    configured, route = room_lights.match(state, command, exact_name=room)
    # A named secondary lamp (e.g. veranda) may have no independent HA area.
    if not configured and room not in _MAIN_LIGHTS:
        return None
    if configured and not route:
        return None
    match = matcher.recognize(state, command, "it", bindings_only=True)
    if not match or not match.target.startswith("light.") or configured and match.target != route.target:
        return None
    for alias in (f"{room} light", f"{room} lights", f"light in the {room}", f"light in {room}"):
        if not _unambiguous(state, alias, match.target):
            return None
    return match


def resolve(state, matcher, text):
    """Match complete English requests and reuse the validated script bindings."""
    clean = " ".join(text.casefold().split())
    request = _LIGHT.fullmatch(clean)
    if not request:
        return False, None
    verb = "accendi" if request[1] == "on" else "spegni"
    phrase = request[2]
    if set(phrase.split()) & _FORBIDDEN:
        return True, None
    heat = re.fullmatch(r"(heating|radiator) in (?:the )?([a-z ]+)", phrase)
    reverse = re.fullmatch(r"([a-z ]+) (heating|radiator)", phrase)
    if heat or reverse:
        noun, room = heat.groups() if heat else (reverse[2], reverse[1])
        noun = "termosifone" if noun == "radiator" else "riscaldamento"
        match = heating_match(state, f"{verb} {noun} in {room}", "it")
        return True, match if match and _unambiguous(state, phrase, match.target) else None
    if phrase in ("bathroom fan", "bathroom extractor fan", "fan in the bathroom",
                  "extractor fan in the bathroom"):
        if catalog_aliases(state).get(("bathroom",)) != {"bagno"}:
            return True, None
        match = matcher.recognize(state, f"{verb} la ventola del bagno", "it", bindings_only=True, allow_fan=True)
        return True, match if match and _unambiguous(state, phrase, match.target) else None
    if set(phrase.split()) & {"heating", "radiator", "heater", "thermostat", "fan"}:
        return True, None
    room = re.sub(r"^light in (?:the )?| light$", "", phrase)
    match = _lamp(state, matcher, verb, room)
    # Other generic installations may still have their own tool for this room.
    return bool(match or room_lights.match(state, f"{verb} {room}", exact_name=room)[0]), match


_TEMP = re.compile(r"set (?:the )?(?P<room>[a-z ]+) (?P<noun>thermostat|heating) to "
                   r"(?P<value>[0-9]{1,2}(?:[.]5| and a half)?) degrees(?: celsius)?[.!]?")
_COLOR = {"white": "bianca", "warm white": "bianca calda", "cool white": "bianca fredda",
          "magenta": "magenta", "blue": "blu", "green": "verde", "red": "rossa",
          "yellow": "gialla", "purple": "viola", "pink": "rosa", "orange": "arancione"}
_SHADE = "|".join(_COLOR)
_PERCENT = r"(?P<percent>one|[0-9]{1,3})(?: ?%| percent)"
_LEVEL = rf"(?:(?P<shade>{_SHADE}) at )?{_PERCENT}"
_SETTING = re.compile(
    rf"(?:(?P<verb>set|dim) (?:the )?)?"
    rf"(?:(?P<before>[a-z ]+?) light|light in (?:the )?(?P<after>[a-z ]+?)) "
    rf"(?:(?:to|at) )?(?:{_LEVEL}|(?P<color>{_SHADE})|(?P<full>full brightness))[.!]?"
)


def temperature(state, text):
    """Never infer units or convert an unsupported fractional setting."""
    match = _TEMP.fullmatch(" ".join(text.casefold().split()))
    if match and not set(match["room"].split()) & _FORBIDDEN:
        value = match["value"].replace(" and a half", ".5")
        proposal = recognize_temperature(state, f"imposta {match['room']} a {value} gradi", "it")
        if proposal and _unambiguous(state, f"{match['room']} {match['noun']}", proposal.target):
            return proposal
    return None


def lamp_setting(state, matcher, text):
    """Translate only complete, explicit settings for one already resolved lamp."""
    match = _SETTING.fullmatch(" ".join(text.casefold().split()))
    if not match:
        return None
    room = match["before"] or match["after"]
    if set(room.split()) & _FORBIDDEN:
        return None
    shade = match["shade"] or match["color"]
    if match["verb"] == "dim" and (shade or match["full"]):
        return None
    lamp = _lamp(state, matcher, "accendi", room)
    if not lamp or lamp.target not in light_levels._NAMES:
        return None
    if shade and lamp.target != _STUDIO_LIGHT:
        return None
    command = "luce " + light_levels._NAMES[lamp.target]
    if shade:
        command += " " + _COLOR[shade]
    if value := match["percent"]:
        command += " al " + ("1" if value == "one" else value) + "%"
    elif match["full"]:
        command += " al 100%"
    return command, lamp.target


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

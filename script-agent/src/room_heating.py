"""Contract of the optional room helper scripts. No raw climate or global control."""
from script_bindings import SECOND
import math
import re

SETPOINT = "script_agent_temperatura_ambiente"
CONTROL = "script_agent_controllo_ambiente"
HEATING_TOOLS = frozenset({SETPOINT, CONTROL})
ROOMS = frozenset({"studio", SECOND.replace(" ", "_"), "soggiorno", "bagno", "camera_da_letto", "corridoio"})
_ROOM_SYNONYMS = {"salone": "soggiorno", "camera": "camera_da_letto"}
_CONTROL = re.compile(
    r"(?P<verb>accendi|spegni|attiva|disattiva) (?:il )?(?:riscaldamento|termosifone) "
    r"(?:(?:in|nel|nello|nella|di|del|dello|della) )?(?P<room>[\w ]+?)[.!]?")
_CONTROL_ONLY = re.compile(r"(accendi|spegni) (?:il )?(termosifone|riscaldamento)[.!]?")


def valid_heat_request(name, args):
    if not isinstance(args, dict):
        return False
    room = args.get("stanza")
    if not isinstance(room, str) or room not in ROOMS:
        return False
    if name == CONTROL:
        return set(args) == {"stanza", "action"} and args["action"] in ("on", "off")
    value = args.get("temperatura")
    return (name == SETPOINT and set(args) == {"stanza", "temperatura"}
            and type(value) in (float, int) and 5 <= value <= 30
            and math.isfinite(value) and (value * 2) % 1 == 0)


def restrict_heating_tool(tool):
    if tool.name not in HEATING_TOOLS:
        return
    props = tool.tool["function"]["parameters"]["properties"]
    offered = [r for r in tool.field_targets.get("stanza", []) if r in ROOMS]
    mapping = {k: ids for k, ids in tool.name_map.get("stanza", {}).items()
               if len(ids) == 1 and ids[0] in offered}
    tool.field_targets["stanza"] = offered
    tool.name_map["stanza"] = mapping
    props["stanza"]["enum"] = sorted(mapping)
    if tool.name == SETPOINT:
        props["temperatura"]["multipleOf"] = 0.5


def _action_room(match):
    return ("on" if match["verb"] in ("attiva", "accendi") else "off", match["room"])


def radiator_only(text):
    return bool(_CONTROL_ONLY.fullmatch(" ".join(text.casefold().split())))


def satellite_heating_match(state, text, language, satellite):
    """Resolve an unqualified command using the registered satellite's area."""
    room = satellite.area_id if satellite else None
    if (room not in ROOMS or not state.hass_info or room not in state.hass_info.areas
            or satellite.entity_id not in state.hass_info.satellites):
        return None
    area = state.hass_info.areas[room]
    match = heating_match(state, f"{text.rstrip('.!')} in {area.name}", language)
    return match if match and match.target == room else None


def control_request(text):
    match = _CONTROL.fullmatch(" ".join(text.casefold().split()))
    return _action_room(match) if match else None


def canonical_room_synonym(state, text, label, end):
    """Expand an exact shortcut only when the catalog agrees on its room."""
    target = _ROOM_SYNONYMS.get(label)
    info = getattr(state, "hass_info", None)
    if not target or not info or target not in info.areas:
        return None

    from action_validation import catalog_aliases, resolve_mentions, words
    canonical = target.replace("_", " ")
    aliases = catalog_aliases(state)
    if (aliases.get(tuple(words(canonical))) != {target}
            or aliases.get((label,), set()) - {target}):
        return None
    position = len(words(text[:end])) - 1
    mentions, _ = resolve_mentions(state, text)
    if any(start <= position < stop and targets != {target} for start, stop, targets in mentions):
        return None
    return canonical


def heating_match(state, text, language):
    from fast_intents import FastMatch
    from action_validation import uncertain_command, words
    if CONTROL not in state.tools or (language or "").lower().replace("_", "-").split("-")[0] != "it":
        return None
    clean = " ".join(text.casefold().split())
    match = _CONTROL.fullmatch(clean)
    if not match or uncertain_command(text):
        return None
    action, label = _action_room(match)
    tool = state.tools[CONTROL]
    choices = [(name, ids[0]) for name, ids in tool.name_map.get("stanza", {}).items()
               if words(name) == words(label) and len(ids) == 1
               and ids[0] in tool.field_targets.get("stanza", ROOMS)]
    if not choices:
        clean = clean.rstrip(".!").rstrip()
        canonical = canonical_room_synonym(state, clean, label, len(clean))
        if canonical:
            return heating_match(state, clean.removesuffix(label) + canonical, language)
    if len(choices) != 1:
        return None
    name, room = choices[0]
    verb = "accendi" if action == "on" else "spegni"
    # Keep the original noun and qualifiers for the catalog and singular-device checks.
    command = verb + clean[match.end("verb"):]
    return FastMatch(command, (CONTROL, {"stanza": name, "action": action}), room)


def readback(name, args, states):
    """Report the room controller's state, never infer physical heat from acceptance."""
    room = args["stanza"]
    enabled = states.get("input_boolean.controllo_temperatura_" + room)
    if enabled not in ("on", "off"):
        return None
    if name == CONTROL:
        return enabled == "on" if enabled == args["action"] else None
    try:
        actual = float(states["input_number.temperatura_obiettivo_" + room])
    except (KeyError, TypeError, ValueError):
        return None
    return enabled == "on" if actual == args["temperatura"] else None

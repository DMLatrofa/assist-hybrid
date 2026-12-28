"""Recognize complete Italian temperature commands for one configured area."""

import math
import re
import unicodedata
from dataclasses import dataclass

from action_validation import _DEGREES, _quantity_value, catalog_aliases, uncertain_command, words
from fast_intents import FastMatch
from room_heating import canonical_room_synonym
from tool_mapping import required_fields


_AMOUNT = rf"(?P<amount>{_DEGREES.pattern})"
_DIRECT = re.compile(rf"(?:metti|mettiamo|imposta|porta) (?P<room>.+) a {_AMOUNT}")
_RECONSTRUCTED = re.compile(rf"imposta {_AMOUNT} (?P<room>.+)")
_CELSIUS = re.compile(r"(?:gradi(?: celsius| e mezzo)?|°\s*c|℃)$")
_ROOM_PREFIX = re.compile(r"^(?:(?:il|lo|la) |l['’])")
_TEMPERATURE_PREFIX = re.compile(
    r"^(?:la (?:temperatura|valvola)|il (?:termostato|termosifone|riscaldamento)) (?:in |nel |nello |nella |di |del |dello |della |dell['’])"
)
_ROOM_FRAGMENT = re.compile(
    rf"(?:e ti )?(?P<room>[a-zàèéìòù]+(?: [a-zàèéìòù]+){{0,4}}?) a {_AMOUNT}[.!]?"
)
_ROOM_ONLY = re.compile(r"[a-zàèéìòù]+(?: [a-zàèéìòù]+){0,4}[.!]?")
_SET_DEGREES = re.compile(
    rf"(?:imposta|metti|mettiamo) (?:la temperatura )?(?:a )?{_AMOUNT}[.!]?"
)


def _normalize(text):
    return " ".join(unicodedata.normalize("NFC", text).casefold().split())


def _celsius_value(match):
    if not match or match["sign"] or not _CELSIUS.search(match["amount"]):
        return None
    value = _quantity_value(match)
    return value if math.isfinite(value) else None


@dataclass(frozen=True)
class AreaPrompt:
    room: str
    target: str
    match: FastMatch | None = None


def _unique_area(state, labels):
    aliases = catalog_aliases(state)
    targets = set().union(*(aliases.get(tuple(words(label)), ()) for label in labels))
    info = getattr(state, "hass_info", None)
    if len(targets) == 1 and info:
        target = next(iter(targets))
        if target in info.areas:
            return target
    return None


def area_fragment(state, text, language, *, reminder=False):
    """Keep an exact area. A missing verb can only lead to a question."""
    clean = _normalize(text)
    if uncertain_command(clean):
        return None
    partial = _ROOM_FRAGMENT.fullmatch(clean)
    if partial:
        if _celsius_value(partial) is None:
            return None
        room = partial["room"]
        match = recognize_temperature(state, f"imposta {room} a {partial['amount']}", language)
        if match:
            return AreaPrompt(room, match.target, match)
    elif (reminder or _ROOM_PREFIX.match(clean)) and _ROOM_ONLY.fullmatch(clean):
        room = clean.rstrip(".!")
        label = _ROOM_PREFIX.sub("", room)
        target = _unique_area(state, {room, label})
        if not target:
            canonical = canonical_room_synonym(state, clean, label, len(room))
            if canonical:
                target = _unique_area(state, {canonical})
        if target:
            return AreaPrompt(room, target)
    return None


def explicit_degrees(text):
    """A complete setting except for the room, never just a value or a question."""
    match = _SET_DEGREES.fullmatch(_normalize(text))
    if _celsius_value(match) is not None:
        return match["amount"]
    return None


def recognize_temperature(state, text, language, *, reconstructed=False):
    """Propose a call only for an exact, unambiguous room and configured script."""
    if (language or "").lower().replace("_", "-").split("-")[0] != "it" or uncertain_command(text):
        return None
    clean = _normalize(text)
    if clean.endswith((".", "!")):
        clean = clean[:-1].rstrip()
    match = _DIRECT.fullmatch(clean)
    if not match and reconstructed:
        match = _RECONSTRUCTED.fullmatch(clean)
    value = _celsius_value(match)
    if value is None:
        return None
    if isinstance(value, float) and value.is_integer():
        value = int(value)

    room = match["room"]
    labels = {room, _ROOM_PREFIX.sub("", room), _TEMPERATURE_PREFIX.sub("", room)}
    target = _unique_area(state, labels)
    if target:
        proposals = _setpoint_proposals(state, text, labels, target, value)
        if proposals:
            return proposals[0] if len(proposals) == 1 else None

    label = _TEMPERATURE_PREFIX.sub("", room)
    if label == room:
        label = _ROOM_PREFIX.sub("", room)
    end = match.end("room")
    canonical = canonical_room_synonym(state, clean, label, end)
    if canonical:
        command = clean[:end - len(label)] + canonical + clean[end:]
        return recognize_temperature(state, command, language, reconstructed=reconstructed)
    return None


def _setpoint_proposals(state, text, labels, target, value):
    proposals = []
    for name, tool in state.tools.items():
        if tool.capability_domains != {"climate"} or tool.intent_actions.get("set") != {}:
            continue
        parameters = (tool.tool.get("function") or {}).get("parameters") or {}
        properties = parameters.get("properties") or {}
        temperatures = [
            field for field, schema in properties.items()
            if schema.get("type") == "number" and field not in tool.name_map
            and tool.field_units.get(field) == "degrees"
        ]
        if len(temperatures) != 1:
            continue
        temperature = temperatures[0]
        for field, mapping in tool.name_map.items():
            if (tool.field_kinds.get(field) != "area"
                    or (field in tool.field_targets and target not in tool.field_targets[field])
                    or properties.get(field, {}).get("type") != "string"
                    or not required_fields(tool) <= {field, temperature}):
                continue
            for label, ids in mapping.items():
                if ids == [target] and _normalize(label) in labels:
                    proposals.append(FastMatch(text, (name, {field: label, temperature: value}), target))
    return proposals

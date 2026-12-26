"""Atomic Italian requests for the Studio bulb's color and brightness."""

from dataclasses import dataclass

import light_levels
import studio_palette
import studio_white
from named_devices import _STUDIO_LIGHT, _parameters
from tool_mapping import map_tool_call

SCRIPT = "script_agent_luce_studio"
_RANGES = {"luminosita": (1, 100), "tonalita": (0, 359),
           "saturazione": (1, 100), "kelvin": (2700, 6500)}


@dataclass(frozen=True)
class Combo:
    shade: str | None
    kelvin: int | None
    percent: int
    base: str


def parse(text):
    """Split off one absolute percentage from one complete color request."""
    from action_validation import _NUMBERS

    clean = light_levels._normalize(text)
    suffix = light_levels._LEVEL.search(clean)
    if not suffix:
        return None
    number = suffix["number"]
    percent = int(number) if number.isdecimal() else _NUMBERS.get(number)
    base = clean[:suffix.start()]
    if percent is None or not 1 <= percent <= 100 or any(mark in base for mark in ".!?"):
        return None
    kelvin = studio_white.preset(base)
    shade = studio_palette.description(base)
    if kelvin is None and shade is None:
        return None
    return Combo(shade, kelvin, percent, base)


def proposal(combo, hs=None):
    args = {"target": "scrivania", "luminosita": combo.percent}
    if combo.kelvin is not None:
        args["kelvin"] = combo.kelvin
    else:
        hs = studio_palette.PALETTE.get(combo.shade, hs)
        if not combo.shade or not studio_palette.valid_shade(combo.shade, hs):
            return None
        args["tonalita"], args["saturazione"] = hs
    return SCRIPT, args


def _adapter(tool):
    if (not tool or tool.name != SCRIPT or tool.exposed is not False
            or tool.tool.get("function", {}).get("name") != SCRIPT
            or tool.intent_actions != {"set": {}} or tool.capability_domains != {"light"}
            or tool.field_kinds != {"target": "entity"}
            or tool.field_targets != {"target": [_STUDIO_LIGHT]}
            or tool.field_units != {"luminosita": "percent", "kelvin": "kelvin"}
            or set(tool.name_map) != {"target"}):
        return False
    labels = tool.name_map["target"]
    if labels.get("scrivania") != [_STUDIO_LIGHT] or any(
            targets != [_STUDIO_LIGHT] for targets in labels.values()):
        return False

    params = _parameters(tool)
    fields = params.get("properties")
    required = params.get("required")
    if (params.get("type") != "object" or not isinstance(fields, dict)
            or set(fields) != {"target", *_RANGES}
            or not isinstance(required, list) or len(required) != 2
            or "target" not in required or "luminosita" not in required):
        return False
    target = fields["target"]
    if not isinstance(target, dict) or target.get("type") != "string":
        return False
    enum = target.get("enum")
    if (not isinstance(enum, list) or len(enum) != len(labels)
            or any(not isinstance(label, str) for label in enum) or set(enum) != labels.keys()):
        return False
    for key, (minimum, maximum) in _RANGES.items():
        field = fields[key]
        if (not isinstance(field, dict) or field.get("type") not in {"number", "integer"}
                or type(field.get("minimum")) not in (int, float) or field["minimum"] != minimum
                or type(field.get("maximum")) not in (int, float) or field["maximum"] != maximum):
            return False
    return True


def validate(state, text, proposals, interpreted_hs=None):
    """Recheck the request, private adapter and both existing lamp authorities."""
    from action_validation import catalog_aliases, words

    rejected = ([], ["invalid-studio-combo"])
    combo = parse(text)
    expected = proposal(combo, interpreted_hs) if combo else None
    if not expected or not proposals or list(proposals) != [expected]:
        return rejected
    args = proposals[0][1]
    if any(type(args[key]) is not type(value) for key, value in expected[1].items()):
        return rejected

    tool = state.tools.get(SCRIPT)
    if not _adapter(tool):
        return rejected
    level = light_levels.Level("scrivania", combo.percent, "scrivania")
    brightness = light_levels.resolve(state, level)
    if (not brightness or brightness[0] != _STUDIO_LIGHT
            or not studio_white.allowed(state, text, combo.kelvin, catalog_aliases(state), words)):
        return rejected

    call = map_tool_call(tool, expected[1], None, state.geometry)
    if (not call.can_run or call.unresolved or call.ambiguous
            or call.variables != {**expected[1], "target": _STUDIO_LIGHT}):
        return rejected
    return [call], []

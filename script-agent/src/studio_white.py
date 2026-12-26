"""White presets and common checks for the two private Studio light scripts."""
import re
import unicodedata

from named_devices import _STUDIO_LIGHT, _hidden_wall_device, _main_light_request, _parameters
import studio_palette

SCRIPT = "script_agent_bianco_studio"
_PRESETS = {"": 2700, "calda": 2700, "caldo": 2700, "neutra": 4000, "neutro": 4000,
            "fredda": 6500, "freddo": 6500}
_ROOM = r"(?:(?:in|nello|dello|di) )?studio"
_TONE = r"bianc[ao](?: (?:cald|neutr|fredd)[ao])?"
_REQUEST = re.compile(
    rf"(?:(?:metti|imposta|accendi) )?(?:la )?"
    rf"(?:(?:(?:luce|lampada) {_ROOM}|scrivania) (?:su |a )?(?P<tone>{_TONE})"
    rf"|(?:luce|lampada) (?P<before>{_TONE}) {_ROOM})[.!]?"
)


def preset(text):
    clean = " ".join(unicodedata.normalize("NFC", text).casefold().split())
    m = _REQUEST.fullmatch(clean)
    if m:
        tone = m["tone"] or m["before"]
        return _PRESETS[tone.partition(" ")[2]]
    return None


def proposal(kelvin):
    return SCRIPT, {"target": "scrivania", "kelvin": kelvin}


def allowed(state, text, kelvin, aliases, split_words):
    """Verify the same unique bulb for white (kelvin) and color (no kelvin)."""
    script = SCRIPT if kelvin is not None else studio_palette.SCRIPT
    tool = state.tools.get(script)
    info = getattr(state, "hass_info", None)
    if not info or not tool or tool.name != script or tool.exposed:
        return False
    params = _parameters(tool)
    fields = params.get("properties") or {}
    ranges = ({"kelvin": (2700, 6500)} if kelvin is not None else
              {"tonalita": (0, 359), "saturazione": (1, 100)})
    if (set(fields) != {"target", *ranges} or set(params.get("required", ())) != set(fields)
            or fields["target"].get("type") != "string"
            or tool.intent_actions != {"set": {}} or tool.capability_domains != {"light"}
            or tool.field_kinds.get("target") != "entity" or set(tool.name_map) != {"target"}
            or tool.name_map["target"].get("scrivania") != [_STUDIO_LIGHT]
            or tool.field_targets.get("target") != [_STUDIO_LIGHT]
            or aliases.get(("scrivania",)) != {_STUDIO_LIGHT}):
        return False
    for key, (minimum, maximum) in ranges.items():
        number = fields[key]
        if (number.get("type") not in {"integer", "number"}
                or number.get("minimum") != minimum or number.get("maximum") != maximum
                or tool.field_units.get(key) != ("kelvin" if key == "kelvin" else None)):
            return False
    _, route = _main_light_request(state, ["studio"], "on", aliases, split_words)
    if not route or route.target != _STUDIO_LIGHT:
        return False
    lamp = info.entities[_STUDIO_LIGHT]
    modes = lamp.attributes.get("supported_color_modes")
    low = lamp.attributes.get("min_color_temp_kelvin")
    high = lamp.attributes.get("max_color_temp_kelvin")
    if not isinstance(modes, (list, tuple, set)):
        return False
    if kelvin is None:
        if "hs" not in modes:
            return False
    elif ("color_temp" not in modes or type(low) is not int or type(high) is not int
          or not 0 < low <= kelvin <= high):
        return False
    tokens = split_words(text)
    if "studio" in tokens:
        from room_lights import match
        configured, active = match(state, "accendi studio")
        if configured and (not active or active.target != _STUDIO_LIGHT):
            return False
    for start in range(len(tokens)):
        for end in range(start + 1, len(tokens) + 1):
            phrase = tuple(tokens[start:end])
            conflicts = set(aliases.get(phrase, ())) - {_STUDIO_LIGHT}
            if phrase == ("studio",):
                conflicts.discard("studio")
            if conflicts and not (phrase == ("luce", "studio") and _hidden_wall_device(info, conflicts)):
                return False
    return True

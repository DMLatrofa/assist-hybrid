"""Absolute Italian brightness requests for individual lamps and the pinned LED group."""
from script_bindings import SECOND
import re
import unicodedata
from dataclasses import dataclass

from models import COLOR_MODES_BRIGHTNESS
from named_devices import (_CORRIDOR_GROUP, _CORRIDOR_MEMBERS, _FLOOR_LAMP, _HOBBY_LIGHT, _STUDIO_LIGHT,
                           _hidden_wall_device, _main_light_request, _parameters)
from tool_mapping import map_tool_call

SCRIPT = "script_agent_intensita_luci"
_NAMES = {_STUDIO_LIGHT: "studio", _HOBBY_LIGHT: SECOND,
          _FLOOR_LAMP: "piantana", _CORRIDOR_GROUP: "corridoio"}
_LABELS = {"studio": "luce dello Studio", SECOND: "luce dello " + SECOND.title(),
           "scrivania": "scrivania", "piantana": "piantana", "corridoio": "luce del corridoio"}
_PERCENT = re.compile(r"%|\b(?:per ?cento|percent(?:age)?)\b")
_LEVEL = re.compile(r"(?:^|,? )(?P<absolute>(?:al|allo|a) |all['’] ?)?"
                    r"(?P<number>[0-9]{1,3}|[a-zé]+)(?: ?%| per ?cento| percent(?:age)?)[.!]?$")
_LIGHT = re.compile(r"\b(?:luce|luci|lampad[ae]|lampadina|led|studio|scrivania|piantana|corridoio|"
                    r"salone|soggiorno|camera|cucina|veranda|bagno|luminosit[àa]|intensit[àa]|"
                    r"mettila|portala|abbassala|alzala|regolala|impostala)\b")
_START = re.compile(r"^(?:(?:e|ora|adesso) )?(?:(?:metti|imposta|accendi|porta|regola|alza|abbassa) )?"
                    r"(?:(?:la |l['’] ?)?(?:luminosit[àa]|intensit[àa]) "
                    r"(?:(?:della|del|dello|delle|dei|di|in) )?)?")
_REFERENCE = re.compile(r"(?:(?:e|ora|adesso) )?(?:mettila|portala|abbassala|alzala|regolala|impostala|"
                        r"(?:la |l['’] ?)?(?:luminosit[àa]|intensit[àa]))?")
_LAMP = re.compile(r"(?:(?:la|il|lo) )?(?:(?:luce|lampada|lampadina) "
                   r"(?:(?:di|della|dello|del|in|nello|nel) )?)?"
                   rf"(?P<name>studio|{re.escape(SECOND)}|scrivania|piantana|corridoio)")
_LEDS = re.compile(r"(?:(?:il |i )?led|(?:le )?luci) (?:(?:del|in|nel) )?corridoio")


def enabled(state):
    scripts = getattr(getattr(state, "overrides", None), "scripts", None)
    return SCRIPT in state.tools or SCRIPT in getattr(scripts, "enabled", ())


def _normalize(text):
    return " ".join(unicodedata.normalize("NFC", text).casefold().split())


def lamp_name(text):
    noun = _normalize(text).removesuffix(".").removesuffix("!")
    if _LEDS.fullmatch(noun):
        return "corridoio"
    match = _LAMP.fullmatch(noun)
    return match["name"] if match else None


@dataclass(frozen=True)
class Level:
    name: str
    percent: int
    noun: str = ""

    @property
    def spoken(self):
        return f"Imposta la {_LABELS[self.name]} al {self.percent}%"


def parse(text):
    """Require a single explicit percentage. An empty name needs session context."""
    from action_validation import _NUMBERS
    clean = _normalize(text)
    suffix = _LEVEL.search(clean)
    if not suffix:
        return None
    raw = suffix["number"]
    level = int(raw) if raw.isdecimal() else _NUMBERS.get(raw)
    if level is None or level > 100:
        return None
    before = clean[:suffix.start()]
    if (re.search(r"\b(?:alza|abbassa)(?:la)?\b", before) and not suffix["absolute"]
            or level == 0 and "accendi" in before.split()):
        return None
    if not before or before in {"e", "ora", "adesso"} or _REFERENCE.fullmatch(before):
        return Level("", level)
    noun = _START.sub("", before)
    name = lamp_name(noun)
    return Level(name, level, noun) if name else None


def candidate(text):
    """Reserve malformed light percentages too, so no area fallback can run."""
    clean = _normalize(text)
    return bool(_PERCENT.search(clean) and (
        _LIGHT.search(clean) or parse(clean) or re.match(r"^(?:e |ora |al )?[\d.,+/% -]+", clean)))


def previous_name(targets):
    return _NAMES.get(targets[0]) if len(targets) == 1 else None


def reserved(state, text):
    return enabled(state) and candidate(text)


def _dimmable(entity):
    modes = entity.attributes.get("supported_color_modes") if entity else None
    return isinstance(modes, (list, tuple, set)) and any(
        isinstance(mode, str) and mode in COLOR_MODES_BRIGHTNESS for mode in modes)


def resolve(state, request):
    """Resolve again against current lamp, exposure, aliases, group and private selector."""
    from action_validation import catalog_aliases, words
    from room_lights import match

    tool = state.tools.get(SCRIPT)
    info = getattr(state, "hass_info", None)
    if (not request or not request.name or not tool or tool.name != SCRIPT or tool.exposed
            or not info or not state.geometry):
        return None
    params = _parameters(tool)
    fields = params.get("properties") or {}
    level = fields.get("luminosita", {})
    allowed = set(tool.field_targets.get("target", ()))
    if (set(fields) != {"target", "luminosita"} or set(params.get("required", ())) != set(fields)
            or fields["target"].get("type") != "string"
            or level.get("type") not in {"number", "integer"}
            or level.get("minimum") != 0 or level.get("maximum") != 100
            or tool.field_units.get("luminosita") != "percent"
            or tool.intent_actions != {"set": {}} or tool.capability_domains != {"light"}
            or tool.field_kinds.get("target") != "entity" or set(tool.name_map) != {"target"}
            or not allowed <= _NAMES.keys()):
        return None
    aliases = catalog_aliases(state)
    key = "studio" if request.name == "scrivania" else request.name
    _, route = _main_light_request(state, key.split(), "on", aliases, words)
    if not route or route.target not in allowed:
        return None
    target = route.target
    entity = info.entities[target]
    if not _dimmable(entity):
        return None
    if target == _CORRIDOR_GROUP and not all(
            _dimmable(info.catalog_entities.get(member)) for member in _CORRIDOR_MEMBERS):
        return None
    if request.name != "scrivania":
        configured, active = match(state, f"accendi {key}")
        if configured and (not active or active.target != target):
            return None
    if target == _STUDIO_LIGHT and aliases.get(("scrivania",)) != {target}:
        return None
    noun = tuple(words(request.noun))
    labels = {noun}
    if noun[0] in {"il", "lo", "la", "le", "i"}:
        labels.add(noun[1:])
    for label in labels:
        conflicts = set(aliases.get(label, ())) - {target}
        if label == tuple(key.split()):
            conflicts.discard(entity.area_id)
        if conflicts and not (target == _STUDIO_LIGHT and label == ("luce", "studio")
                              and _hidden_wall_device(info, conflicts)):
            return None
    labels = [label for label, ids in tool.name_map["target"].items()
              if ids == [target] and words(label) == words(route.label)]
    if len(labels) != 1:
        return None
    return target, (SCRIPT, {"target": labels[0], "luminosita": request.percent})


def validate(state, text, proposals):
    result = resolve(state, parse(text))
    if result:
        target, expected = result
        if list(proposals) == [expected] and type(proposals[0][1]["luminosita"]) is int:
            call = map_tool_call(state.tools[SCRIPT], expected[1], None, state.geometry)
            if (call.can_run and not call.unresolved and not call.ambiguous
                    and call.variables == {**expected[1], "target": target}):
                return [call], []
    return [], ["invalid-light-level"]

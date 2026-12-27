"""Conservative, deterministic checks for proposed Home Assistant script calls.

Script schemas identify target granularity and common action fields. Unknown
semantics require an explicit script invocation or an administrator-supplied
signature. Registry discovery never grants execution permission.
"""
import math
import re
import unicodedata
import room_heating as heating
import studio_white
import studio_palette
import light_levels
import studio_combo
from collections import defaultdict
from copy import deepcopy
from dataclasses import dataclass, replace

from script_bindings import BINDINGS
from named_devices import (DEVICE_TOOL_TARGETS, _CORRIDOR_GROUP, _LIGHTS, _STUDIO_TOOL, has_named_device_routes,
                           named_device_request)
from tool_mapping import _valid_value, map_tool_call, required_fields

_WORD = re.compile(r"\w+", re.UNICODE)
_ON = {"accendi", "accendere", "accendila", "accendilo", "on"}
_OFF = {"spegni", "spegnere", "spegnila", "spegnilo", "off"}
_SET = {"metti", "mettiamo", "mettila", "mettilo", "mettile", "mettili", "imposta", "porta",
        "portala", "abbassa", "alzala", "regola", "set", "dim"}
_LEADING_ACTION = re.compile(
    r"^\s*(?:(?:turn|switch)\s+(?:on|off)|"
    + "|".join(sorted(_ON | _OFF | _SET, key=len, reverse=True)) + r")\b\s*", re.I,
)
_CLIMATE_NOUNS = {"valvola", "valvole", "termosifone", "termosifoni", "termostato",
                  "termostati", "thermostat", "thermostats", "radiatore", "radiatori",
                  "radiator", "radiators"}
_SINGULAR_CLIMATE_NOUNS = {"valvola", "termosifone", "termostato", "thermostat", "radiatore", "radiator"}
_TARGET_QUALIFIERS = set("""la il lo le gli i l un una uno di del della dei delle dello dell
    da dal dalla dallo dai dalle in nel nello nella nei nelle sul sulla al allo alla
    a ai alle the in at of""".split()) | _CLIMATE_NOUNS
_FILLER = set("""la il lo le gli i l un una uno di del della dei delle dello dell
    da dal dalla dallo dai dalle in nel nello nella nei nelle sul sulla al allo alla a ai alle per cento
    luce luci lampada lampade dispositivo dispositivi stanza stanzae area piano
    ora adesso poi per favore please the light lights device devices room
    turn to at percent percentage brightness luminosita luminosità livello
    color colore temperatura temperature riscaldamento heating gradi celsius kelvin k c e and
    """.split()) | _ON | _OFF | _SET | _CLIMATE_NOUNS
_TARGET_WRAPPERS = _TARGET_QUALIFIERS | {
    "please", "luce", "luci", "lampada", "lampade", "light", "lights", "lamp", "lamps",
    "dispositivo", "dispositivi", "device", "devices", "stanza", "room",
    "riscaldamento", "heating",
}
_SMALL = ["zero", "uno", "due", "tre", "quattro", "cinque", "sei", "sette",
          "otto", "nove", "dieci", "undici", "dodici", "tredici",
          "quattordici", "quindici", "sedici", "diciassette", "diciotto", "diciannove"]
_TENS = ("venti", "trenta", "quaranta", "cinquanta", "sessanta", "settanta", "ottanta", "novanta")
_NUMBERS = {word: n for n, word in enumerate(_SMALL)}
for n, word in zip(range(20, 100, 10), _TENS):
    _NUMBERS[word] = n
    for unit in range(1, 10):
        stem = word[:-1] if unit in (1, 8) else word
        _NUMBERS[stem + _SMALL[unit]] = n + unit
        if unit == 3:
            _NUMBERS[stem + "tré"] = n + unit
_NUMBERS["cento"] = 100
_NUMBER = r"(?:\d+(?:[.,]\d+)?|" + "|".join(sorted(_NUMBERS, key=len, reverse=True)) + r")"
_MINUS_SIGNS = "−﹣－‐‑‒–—―"
_PLUS_SIGNS = "+﹢＋"
_SIGNS = re.escape("-" + _MINUS_SIGNS + _PLUS_SIGNS)
_QUANTITY_SIGN = r"(?:(?P<sign>[" + _SIGNS + r"]|(?:meno|più|piu|plus|minus)\b)\s*)?"
_QUANTITY_PREFIX = r"(?<![\w" + _SIGNS + r"~≈±.,])" + _QUANTITY_SIGN
_QUANTITY = _QUANTITY_PREFIX + r"(?P<number>" + _NUMBER + r")"
_PERCENT = re.compile(_QUANTITY + r"\s*(?:%|per\s+cento\b|percent(?:age)?\b)", re.I)
# A split decade is accepted only with the Italian spoken unit.
_SPLIT_DEGREES = (r"(?:" + "|".join(_TENS) + r")\s+(?:" + "|".join(_SMALL[1:10])
                  + r")(?=\s+gradi\b)")
_DEGREES = re.compile(
    _QUANTITY_PREFIX + r"(?P<number>" + _SPLIT_DEGREES + "|" + _NUMBER + r")"
    r"\s*(?:°\s*c\b|℃|gradi\b(?:\s+celsius\b|(?P<half>\s+e\s+mezzo\b))?|degrees?\b)",
    re.I,
)
_TEMPERATURE_REVISION = re.compile(
    # ASR may produce "è a 21 gradi". Only unaccented "e" links directly.
    r"(?:(?:(?P<link>e\s+)|è\s+)?a\s+)?(?P<amount>" + _DEGREES.pattern + r")(?P<ending>[.!?¿？؟]?)",
    re.I,
)
_VALUE_PREFIX = re.compile(r"(?:(?:e|a|al|non|forse)\s+)*" + _QUANTITY + r"(?!\w)", re.I)
_KELVIN = re.compile(_QUANTITY + r"\s*(?:kelvin\b|k\b)", re.I)
_UNITS = (("percent", _PERCENT), ("degrees", _DEGREES), ("kelvin", _KELVIN))
_UNIT_WORDS = {"gradi", "celsius", "degree", "degrees", "fahrenheit", "kelvin",
               "per cento", "percent", "percentage", "k", "c"}
_MALFORMED_QUANTITY = re.compile(
    r"(?<!\w)[.,]\d|[~≈±]\s*\d|[" + _SIGNS + r"]\s*[" + _SIGNS + r"]\s*\d"
)
_SIGN_MARK = re.compile(r"(?<!\w)[" + _SIGNS + r"~≈±]")
_UNIT_MARK = re.compile(r"[%°℃℉]")
_UNIT_SUFFIX = re.compile(
    r"^[\s.,/;:()\[\]]*(?:" + "|".join(sorted(_UNIT_WORDS, key=len, reverse=True)) + r")\b"
)
_FAHRENHEIT = re.compile(_QUANTITY + r"\s*(?:°\s*f\b|(?:gradi\s+)?fahrenheit\b|gradi\s+f\b|℉)", re.I)
_ALTERNATIVE_VALUE = re.compile(
    r"\b" + _NUMBER + r"\s+(?:o|oppure|or)\s+[" + _SIGNS + r"]?\s*" + _NUMBER + r"\b", re.I
)
_HALF_SUFFIX = re.compile(r"^[\s,]*(?:(?:e|ed)\s+)?(?:(?:un|una)\s+)?(?:mezz[oa]|metà)\b")
_EXTRA_DEGREES_BEFORE = re.compile(r"\b" + _NUMBER + r"[\s,]+$")
_EXTRA_DEGREES_AFTER = re.compile(r"^[\s,.]*(?:(?:e|ed)\s+)?" + _QUANTITY_SIGN + _NUMBER + r"(?!\w)")
_ABSOLUTE_DEGREES = re.compile(r"\b(?:a|to|at)\s*$")
_DELTA_DEGREES = re.compile(r"\b(?:di|by)\s*$")
_RELATIVE_DEGREES = {"abbassa", "abbassala", "abbassalo", "alza", "alzala", "alzalo",
                     "aumenta", "diminuisci", "riduci", "incrementa", "decrementa"}


def words(text):
    return _WORD.findall(unicodedata.normalize("NFC", str(text)).casefold())


def _quantity_value(match):
    number = match["number"]
    number_words = number.split()
    if len(number_words) == 2:
        value = sum(_NUMBERS[word] for word in number_words)
    else:
        value = _NUMBERS[number] if number in _NUMBERS else float(number.replace(",", "."))
    if "half" in match.re.groupindex and match["half"]:
        if "." in number or "," in number:
            return math.nan
        value += 0.5
    sign = match["sign"]
    return -value if sign and sign in {*_MINUS_SIGNS, "-", "meno", "minus"} else value


def _intent(text):
    tokens = words(text)
    found = set()
    if any(w in _ON for w in tokens) or "turn on" in " ".join(tokens):
        found.add("on")
    if any(w in _OFF for w in tokens) or "turn off" in " ".join(tokens):
        found.add("off")
    if any(w in _SET for w in tokens):
        found.add("set")
    units = {}
    normalized = unicodedata.normalize("NFC", text).casefold()
    for key, pattern in _UNITS:
        matches = list(pattern.finditer(normalized))
        if matches:
            units[key] = [_quantity_value(match) for match in matches]
    return found, units


def _valid_units(units, text):
    normalized = unicodedata.normalize("NFC", text).casefold()
    if (_MALFORMED_QUANTITY.search(normalized) or _FAHRENHEIT.search(normalized)
            or _ALTERNATIVE_VALUE.search(normalized)):
        return False
    if units:
        matches = {unit: list(pattern.finditer(normalized)) for unit, pattern in _UNITS if unit in units}
        spans = [match.span() for values in matches.values() for match in values]
        if any(_UNIT_SUFFIX.match(normalized[end:]) for _, end in spans):
            return False
        if any(not any(start <= mark.start() < end for start, end in spans)
               for mark in _UNIT_MARK.finditer(normalized)):
            return False
        if any(not any(start <= mark.start() < end for start, end in spans)
               and mark.start() < max(end for _, end in spans)
               for mark in _SIGN_MARK.finditer(normalized)):
            return False
        for match in matches.get("degrees", ()):
            before, after = normalized[:match.start()], normalized[match.end():]
            prefix = set(words(before))
            absolute = bool(_ABSOLUTE_DEGREES.search(before))
            if (_HALF_SUFFIX.match(after) or _EXTRA_DEGREES_AFTER.match(after)
                    or _EXTRA_DEGREES_BEFORE.search(before) or _DELTA_DEGREES.search(before)
                    or (prefix & _RELATIVE_DEGREES and not absolute)):
                return False
            # Preserve a sign only in a complete explicit setting. A relative
            # value fragment must never acquire a setpoint by being clarified.
            if match["sign"] and (not absolute or not prefix & _SET or not prefix - _FILLER):
                return False
    return all(
        math.isfinite(value) and (unit != "percent" or 0 <= value <= 100)
        and (unit != "kelvin" or value >= 0)
        for unit, values in units.items() for value in values
    )


def _conflicting_values(actions, units):
    return (len(actions) > 1 or len(units) > 1 or any(len(values) != 1 for values in units.values())
            or ("off" in actions and bool(units)))


def uncertain_command(text):
    return bool(any(char in "?¿？؟" or unicodedata.category(char) == "Cf" for char in text)
                or re.search(
                    r"\b(?:non|no|mai|senza|evita|evitare|forse|not|never|maybe|without|avoid|"
                    r"if|se|qualora|unless|come|cosa|quanto|"
                    r"perché|what|how|why|spiega|explain|potresti)\b|\bdo\s+not\b|don['’]t", text, re.I))


def clarification_base(text):
    actions, units = _intent(text)
    if len(actions) != 1 or _conflicting_values(actions, units) or not _valid_units(units, text):
        return None
    action = {"on": "accendi", "off": "spegni", "set": "imposta"}[next(iter(actions))]
    for _, pattern in _UNITS:
        match = pattern.search(text.casefold())
        if match:
            action += " " + match.group(0)
    return action


def catalog_aliases(state):
    """Names and all possible IDs, including catalog entries with no execution permission."""
    cached = getattr(state, "assist_index", None)
    if (cached and cached[0] is state.tools and cached[1] is state.hass_info
            and cached[2] is state.overrides and cached[3] == state.configuration_revision):
        return cached[4]
    aliases = defaultdict(set)
    for tool in state.tools.values():
        for mapping in tool.name_map.values():
            for name, ids in mapping.items():
                aliases[tuple(words(name))].update(ids)
    info = getattr(state, "hass_info", None)
    if info:
        entities = {**info.catalog_entities, **info.entities}
        overrides = getattr(state, "overrides", None)
        names = getattr(overrides, "names", None)
        device_aliases = getattr(names, "device", {})
        configured_names = getattr(names, "names_for", None)
        for target, entity in entities.items():
            device_id = entity.device_id or ""
            default_name = info.device_names.get(device_id)
            for device_name in device_aliases.get(device_id, [default_name] if default_name else []):
                aliases[tuple(words(device_name))].add(target)
            for name in (configured_names("entity", target, entity.names)
                         if configured_names else entity.names):
                aliases[tuple(words(name))].add(target)
        for collection, attr in ((info.areas, "area_id"), (info.floors, "floor_id")):
            for obj in collection.values():
                target = getattr(obj, attr)
                kind = attr.removesuffix("_id")
                for name in (configured_names(kind, target, obj.names)
                             if configured_names else obj.names):
                    aliases[tuple(words(name))].add(target)
    return {name: ids for name, ids in aliases.items() if name}


def index_assist(state):
    """Build only on a published snapshot. No live state or action approvals are cached."""
    state.assist_index = None
    if not getattr(state, "auto_scripts", False):
        return
    from room_lights import infer_shortcuts
    aliases = catalog_aliases(state)
    state.assist_index = (state.tools, state.hass_info, state.overrides,
                          state.configuration_revision, aliases, infer_shortcuts(state))



def uses_individual_light_routes(state):
    overrides = getattr(state, "overrides", None)
    scripts = getattr(overrides, "scripts", None)
    names = {_LIGHTS, _STUDIO_TOOL, light_levels.SCRIPT}
    return bool(names.intersection(state.tools) or names.intersection(getattr(scripts, "enabled", ())))


def area_light_request_allowed(state, text, target, kind="area"):
    # The installation's lighting routes authorize exact entities. A room or
    # floor selector has no corresponding limit on which lights HA will affect.
    if uses_individual_light_routes(state):
        return False

    info = getattr(state, "hass_info", None)
    if not info:
        return True
    lights = {key for source in (info.catalog_entities, info.entities)
              for key, entity in source.items() if entity.domain == "light"
              and (entity.area_id == target if kind == "area"
                   else state.geometry.floor_of(key) == target)}
    if not lights:
        # Legacy integrations can expose an area tool without exposing
        # any entity inventory for its rooms.
        return True
    if not lights <= info.entities.keys() or lights.intersection(getattr(state.geometry, "group_ids", ())):
        return False
    if len(lights) == 1:
        return True
    tokens = set(words(text))
    return (bool(tokens.intersection({"luci", "lampade", "lampadine", "lights", "lamps"}))
            and not tokens.intersection({"luce", "lampada", "lampadina", "light", "lamp"}))


def area_light_targets(state, tool):
    properties = ((tool.tool.get("function") or {}).get("parameters") or {}).get("properties") or {}
    required = required_fields(tool)
    brightness = properties.get("luminosita", {})
    if (tool.capability_domains != {"light"} or tool.field_kinds.get("stanza") != "area"
            or tool.name_map.keys() != {"stanza"} or "stanza" not in required
            or not required <= {"stanza", "luminosita"}
            or _field_unit(tool, "luminosita") != "percent"
            or properties.get("stanza", {}).get("type") != "string"
            or brightness.get("type") not in {"number", "integer"}):
        return set()
    for action, value in {"on": 100, "off": 0}.items():
        signature = tool.intent_actions.get(action)
        if signature != {"luminosita": value} or not _valid_value(brightness, signature["luminosita"]):
            return set()
    info = getattr(state, "hass_info", None)
    if not info:
        return set()
    return {target for target in tool.field_targets.get("stanza", ())
            if target in info.areas and info.areas[target].area_id == target}


@dataclass(frozen=True)
class DirectLight:
    area: str
    light: str
    device: str | None
    tool: str
    label: str
    level: int
    shortcut: str = ""

    @property
    def target(self):
        return self.area

    @property
    def proposal(self):
        return self.tool, {"stanza": self.label, "luminosita": self.level}


def _single_light_route(state, tokens, ids, level, *, allow_area_name=False):
    """Treat an area as a single lamp only if the entire registry agrees."""
    info = getattr(state, "hass_info", None)
    if not info or not tokens or (not allow_area_name and (len(tokens) < 2 or tokens[0] != "luce")):
        return None
    areas = set(ids).intersection(info.areas)
    if len(areas) != 1 or set(ids).intersection(info.floors):
        return None
    area = next(iter(areas))
    sources = (info.catalog_entities, info.entities)
    lights = {key for source in sources for key, entity in source.items()
              if key.startswith("light.") and entity.area_id == area}
    if len(lights) != 1:
        return None
    key = next(iter(lights))
    light = info.entities.get(key)
    if (not light or key in state.geometry.group_ids or state.geometry.area_of(key) != area
            or any(item.entity_id != key or item.area_id != area or item.platform == "group"
                   or item.device_id != light.device_id for source in sources
                   if (item := source.get(key)) is not None)):
        return None
    # A device name can appear on the relay and diagnostics of the very
    # same light. Never collapse other devices, areas or hidden lights.
    if len(ids) > 1 and key not in ids:
        return None
    for other in set(ids) - {area, key}:
        entries = [source[other] for source in sources if other in source]
        if not light.device_id or not entries or any(
                item.area_id != area or item.device_id != light.device_id
                or item.platform == "group" or item.domain in {"group", "light"}
                for item in entries):
            return None
    routes = []
    for name, tool in state.tools.items():
        for field, mapping in tool.name_map.items():
            if tool.field_kinds.get(field) == "entity" and any(
                    tuple(words(label)) == tokens for label in mapping):
                return None
        if area in area_light_targets(state, tool):
            routes.append((name, tool))
    if len(routes) != 1:
        return None
    name, tool = routes[0]
    labels = [label for label, targets in tool.name_map["stanza"].items()
              if tuple(words(label)) == tokens and targets == [area]]
    if len(labels) != 1:
        return None
    names = getattr(getattr(state, "overrides", None), "names", None)
    current = info.areas[area].names
    if names:
        current = names.names_for("area", area, current, tool.name, "stanza")
    if not any(tuple(words(label)) == tokens for label in current):
        return None
    return DirectLight(area, key, light.device_id, name, labels[0], level)


def single_light_area(state, tokens, ids):
    route = _single_light_route(state, tokens, ids, 100)
    return route.area if route else None


def direct_light_request(state, text):
    """Return whether the literal name is an area, plus the only safe binding."""
    from room_lights import match
    configured, binding = match(state, text)
    if configured:
        return True, binding if isinstance(binding, DirectLight) else None
    tokens = words(text)
    if len(tokens) < 2 or tokens[0] not in ("accendi", "spegni"):
        return False, None
    info = getattr(state, "hass_info", None)
    if len(tokens) == 2:
        # The outdoor light uses the existing single-light area script.
        # Reuse its registry checks and retain the dispatch-time recheck.
        if (tokens[1] not in {"fuori", "esterno"} or not info
                or "luce_fuori" not in info.areas):
            return False, None
        if (not re.fullmatch(r"(accendi|spegni) (fuori|esterno)[.!]?",
                             " ".join(text.casefold().split()))
                or (tokens[1],) in catalog_aliases(state)):
            return True, None
        _, route = direct_light_request(state, f"{tokens[0]} luce fuori")
        if not route or route.area != "luce_fuori" or route.light != BINDINGS["outside"]:
            return True, None
        return True, route
    start = 2 if tokens[1] == "la" else 1
    label = tuple(tokens[start:])
    if not info or len(label) < 2 or label[0] != "luce":
        return False, None
    aliases = catalog_aliases(state)
    ids = aliases.get(label, set())
    if not ids.intersection(info.areas):
        return False, None
    mentions, _ = resolve_mentions(state, text)
    if (mentions != [(start, len(tokens), ids)] or label[1:] in aliases
            or (label[1] in {"in", "di"} and label[2:] in aliases)
            or uncertain_command(text) or "e" in label):
        return True, None
    level = 100 if tokens[0] == "accendi" else 0
    return True, _single_light_route(state, label, ids, level)


def _spoken_alias_allowed(state, tool, field, target, label, info):
    if any(tuple(words(name)) == label and target in ids for name, ids in tool.name_map[field].items()):
        return True
    # Older selectors may lack populated device aliases. Only a registry-provided
    # device name without a configured override can supplement such a selector.
    # Current selectors already build these aliases into each field.
    if not info or field in tool.field_targets or tool.field_kinds.get(field) != "entity":
        return False
    entity = info.entities.get(target)
    if not entity or not entity.device_id:
        return False
    overrides = getattr(state, "overrides", None)
    names = getattr(overrides, "names", None)
    if names and (entity.device_id in names.device or names.is_overridden("entity", target)
                  or target in names.field_names(tool.name, field)):
        return False
    default = info.device_names.get(entity.device_id)
    if not default or tuple(words(default)) != label:
        return False
    return not any(tuple(words(name)) == label for other in state.tools.values()
                   for mapping in other.name_map.values() for name in mapping)



def missing_letter(value, name):
    """A single omission can identify a conflicting name, never authorize a call."""
    return len(name) == len(value) + 1 and any(
        name[:i] + name[i + 1:] == value for i in range(len(name)))


def truncated_target_ids(state, text):
    """Collect possible targets of a partial name for use only as a correction guard."""
    if uncertain_command(text):
        return set()
    tokens = words(_LEADING_ACTION.sub("", text, count=1))
    aliases = catalog_aliases(state)
    if tuple(tokens) in aliases:
        return set()
    while tokens and tokens[0] in _TARGET_WRAPPERS:
        tokens.pop(0)
    while tokens and tokens[-1] in _TARGET_WRAPPERS:
        tokens.pop()
    name = tuple(tokens)
    if not name or not name[-1].isalpha() or name in aliases:
        return set()
    end = name[-1]
    # A partial last word in "studio hob" distinguishes it from plain "studio".
    if len(name) == 1 and len(end) < 4:
        return set()
    return {target for alias, ids in aliases.items()
            if alias[:-1] == name[:-1] and (
                alias[-1].startswith(end) or missing_letter(end, alias[-1]) or
                (alias[-1].startswith(end[:4]) and abs(len(alias[-1]) - len(end)) <= 2))
            for target in ids}


def _mention_ids(mentions):
    return {target for _, _, ids in mentions for target in ids}


def correction_target_conflict(state, readings, *, room_choice=None):
    """Detect incompatible target evidence across both recordings."""
    candidates = []
    for text in readings:
        # A repetition of an unresolved two-room spelling is not new evidence
        # for the longer name. Keep the explicit base and ask for an ordinal.
        repeated = room_choice and room_choice.contains_unresolved_name(text)
        ids = (not repeated and truncated_target_ids(state, text)) or _mention_ids(
            resolve_mentions(state, text)[0])
        if ids:
            candidates.append(ids)
    return bool(candidates and not set.intersection(*candidates))


def compatible_correction(state, first, second, *, guard_prefix=False):
    """Require one consistent action and no conflicting explicit targets or units."""
    if any(uncertain_command(t) for t in (first, second)):
        return False
    first_domains = _requested_domains(words(first))
    second_domains = _requested_domains(words(second))
    if (first_domains and second_domains and first_domains != second_domains) or climate_number_conflicts(first, second):
        return False
    first_actions, first_units = _intent(first)
    second_actions, second_units = _intent(second)
    if len(first_actions) != 1 or (second_actions and second_actions != first_actions):
        return False
    if (_conflicting_values(first_actions, first_units)
            or _conflicting_values(first_actions | second_actions, second_units)
            or not _valid_units(first_units, first) or not _valid_units(second_units, second)
            or (first_units and second_units and first_units != second_units)):
        return False
    if "degrees" in first_units and "degrees" in second_units:
        first_degrees = _DEGREES.search(unicodedata.normalize("NFC", first).casefold())
        second_degrees = _DEGREES.search(unicodedata.normalize("NFC", second).casefold())
        if bool(first_degrees["sign"]) != bool(second_degrees["sign"]):
            return False
    first_mentions, first_tokens = resolve_mentions(state, first)
    second_mentions, second_tokens = resolve_mentions(state, second)
    if (any("degrees" in units and mentions and _overlaps_target(_unit_word_positions(text), mentions)
            for text, units, mentions in ((first, first_units, first_mentions),
                                          (second, second_units, second_mentions)))
            or _uncovered_number(first, first_mentions, first_tokens)
            or _uncovered_number(second, second_mentions, second_tokens)
            or (first_units and _uncovered_unit(first, first_mentions, first_tokens))
            or (second_units and _uncovered_unit(second, second_mentions, second_tokens))):
        return False
    first_ids, second_ids = _mention_ids(first_mentions), _mention_ids(second_mentions)
    if guard_prefix:
        first_prefix = truncated_target_ids(state, first)
        second_prefix = truncated_target_ids(state, second)
        if first_prefix or second_prefix:
            first_ids, second_ids = first_prefix or first_ids, second_prefix or second_ids
            return not (first_ids and second_ids and first_ids.isdisjoint(second_ids))
    return not (first_ids and second_ids and first_ids != second_ids)


def preserves_reading(state, effective, reading):
    """A recovered command may fill gaps but must retain explicit local constraints."""
    if not compatible_correction(state, effective, reading, guard_prefix=True):
        return False
    # Compatibility checks equality when both texts name a value or target.
    # A missing one is fine in a clarification fragment, never in the result.
    if _intent(reading)[1] and not _intent(effective)[1]:
        return False
    effective_ids = _mention_ids(resolve_mentions(state, effective)[0])
    prefix_ids = truncated_target_ids(state, reading)
    if prefix_ids:
        if not effective_ids or not effective_ids <= prefix_ids or not clarification_slots(state, effective):
            return False
    elif resolve_mentions(state, reading)[0] and not effective_ids:
        return False
    before, after = words(reading), words(effective)
    if not _requested_domains(before).issubset(_requested_domains(after)):
        return False
    qualifiers = {"dispositivo", "dispositivi", "device", "devices", "gruppo", "gruppi", "group",
                  "piano", "floor", "stanza", "room", "area", "riscaldamento", "heating", "ventola",
                  "luce", "luci", "lampada", "lampade"} | _CLIMATE_NOUNS
    return (set(before) & qualifiers).issubset(after)


def corrected_command(state, first, answer):
    """Combine compatible corrected turns without repeating values or targets."""
    if ("termosifone" in words(answer) and heating.control_request(answer)
            and clarification_slots(state, first)):
        # A compatible complete restatement must retain the singular device check.
        return answer
    if heating.radiator_only(first):
        answer = re.sub(r"^(?:il|lo|la)\s+", "", answer.strip(), count=1, flags=re.I)
    # Remove a repeated leading action before combining a full restatement.
    answer = _LEADING_ACTION.sub("", answer, count=1)
    if clarification_base(first) == first.strip().casefold():
        return merge_clarification(first, answer)
    first_mentions, _ = resolve_mentions(state, first)
    _, first_units = _intent(first)
    _, answer_units = _intent(answer)
    first_domains = _requested_domains(words(first))
    answer_domains = _requested_domains(words(answer))
    if first_mentions and (first_domains or not answer_domains):
        if first_units or not answer_units:
            return first
        values = [m.group(0) for _, pattern in _UNITS
                  for m in pattern.finditer(answer)]
        return first.rstrip(" .!") + " a " + " ".join(values)
    if first_units:
        for _, pattern in _UNITS:
            answer = pattern.sub(" ", answer)
        answer = re.sub(r"\b(?:a|al|alla)\s*$", "", answer.strip(" .!"), flags=re.I)
    return (first.rstrip(" .!") + " " + answer.strip()).strip()


def known_alias(state, text):
    return tuple(words(text)) in catalog_aliases(state)


def resolve_mentions(state, text, satellite=None):
    """Match complete token sequences, preferring the longest overlapping name."""
    tokens = words(text)
    aliases = catalog_aliases(state)
    candidates = []
    for name, ids in aliases.items():
        for start in range(len(tokens) - len(name) + 1):
            if tuple(tokens[start:start + len(name)]) == name:
                candidates.append((start, start + len(name), set(ids)))
    chosen = []
    for start, end, ids in sorted(candidates, key=lambda x: (-(x[1]-x[0]), x[0])):
        if any(start < b and a < end for a, b, _ in chosen):
            continue
        chosen.append((start, end, ids))
    return sorted(chosen), tokens


def _unit_word_positions(text):
    positions = set()
    normalized = unicodedata.normalize("NFC", text).casefold()
    for _, pattern in _UNITS:
        for match in pattern.finditer(normalized):
            before = len(words(normalized[:match.start()]))
            positions.update(range(before, before + len(words(match.group(0)))))
    return positions


def _overlaps_target(positions, mentions):
    return any(positions.intersection(range(start, end)) for start, end, _ in mentions)


def _uncovered_number(text, mentions, tokens):
    covered = _unit_word_positions(text)
    for start, end, _ in mentions:
        covered.update(range(start, end))
    return any(i not in covered and (token.isdecimal() or (
        token in _NUMBERS and token not in _TARGET_QUALIFIERS
    )) for i, token in enumerate(tokens))


def _uncovered_unit(text, mentions, tokens):
    covered = _unit_word_positions(text)
    for start, end, _ in mentions:
        covered.update(range(start, end))
    return any(i not in covered and token in _UNIT_WORDS for i, token in enumerate(tokens))


def qualified_clarification_target(state, text):
    """Recognize an alias, climate qualifier or explicit quantity in a reply."""
    mentions, tokens = resolve_mentions(state, text)
    actions, units = _intent(text)
    if (len(mentions) > 1 or actions or uncertain_command(text)
            or _conflicting_values(actions, units) or not _valid_units(units, text)):
        return False
    covered = _unit_word_positions(text)
    if "degrees" in units and _overlaps_target(covered, mentions):
        return False
    for start, end, _ in mentions:
        covered.update(range(start, end))
    return bool(mentions or units or has_climate_qualifier(text)) and all(
        i in covered or token in _TARGET_QUALIFIERS for i, token in enumerate(tokens))


def clarification_slots(state, text):
    """Return the target mentions and units of an otherwise understood command."""
    actions, units = _intent(text)
    if (len(actions) != 1 or uncertain_command(text) or _conflicting_values(actions, units)
            or not _valid_units(units, text)):
        return None
    mentions, tokens = resolve_mentions(state, text)
    if units and _uncovered_unit(text, mentions, tokens):
        return None
    covered = _unit_word_positions(text)
    if _switch_action(tokens):
        covered.add(0)
    if "degrees" in units and _overlaps_target(covered, mentions):
        return None
    for start, end, _ in mentions:
        covered.update(range(start, end))
    if any(i not in covered and token not in _FILLER for i, token in enumerate(tokens)):
        return None
    return mentions, units


def has_climate_qualifier(text):
    return bool(_CLIMATE_NOUNS.intersection(words(text)))


def has_target_qualifier(text):
    tokens = words(text)
    return bool(_requested_domains(tokens) or {
        "dispositivo", "device", "gruppo", "gruppi", "group", "piano", "floor", "stanza", "room",
    }.intersection(tokens))


def climate_number_conflicts(first, second):
    """Keep an explicitly singular or plural climate target across corrections."""
    plural = _CLIMATE_NOUNS - _SINGULAR_CLIMATE_NOUNS
    first_words, second_words = set(words(first)), set(words(second))
    first_number = (bool(first_words & _SINGULAR_CLIMATE_NOUNS), bool(first_words & plural))
    second_number = (bool(second_words & _SINGULAR_CLIMATE_NOUNS), bool(second_words & plural))
    return any(first_number) and any(second_number) and first_number != second_number


def repair_clarification_base(state, text):
    """Allow a new, explicit reply to replace one garbled nominal target."""
    base = clarification_base(text)
    if not base or uncertain_command(text) or has_target_qualifier(text):
        return None
    mentions, tokens = resolve_mentions(state, text)
    if len(mentions) > 1:
        return None
    unit_positions = _unit_word_positions(text)
    if unit_positions and _uncovered_unit(text, mentions, tokens):
        return None
    covered = unit_positions | {i for start, end, _ in mentions for i in range(start, end)}
    extra = {i for i, token in enumerate(tokens) if i not in covered and token not in _FILLER}
    if len(extra) != 1:
        return None
    index = extra.pop()
    if (index == 0 or not tokens[index].isalpha() or not set(tokens[:index]) & (_ON | _OFF | _SET)
            or (unit_positions and index > min(unit_positions))):
        return None
    if not mentions and tokens[index - 1] in {"del", "della", "dello", "dei", "delle", "degli"}:
        return base
    if not mentions or tokens[index + 1:index + 2] != ["di"]:
        return None
    start, _, ids = mentions[0]
    if start != index + 2 or len(ids) != 1:
        return None
    target = next(iter(ids))
    geometry = state.geometry
    if ("." in target and geometry and target not in getattr(geometry, "group_members", {})
            and target not in getattr(geometry, "group_ids", ())):
        return base
    return None


def merge_clarification(pending, answer):
    """Replace a repeated or explicitly corrected value in a pending command."""
    base = clarification_base(pending)
    if base and base == pending:
        action, _, value = base.partition(" ")
        if value and _intent(answer)[1]:
            return action + " " + answer
        if value and has_climate_qualifier(answer):
            return f"{action} {answer.strip(' .!')} a {value}"
    return pending + " " + answer


def _signature(tool, intent, units):
    if tool.intent_actions:
        return tool.intent_actions.get(intent) or (
            {} if intent in tool.intent_actions and not tool.intent_actions[intent] else None)
    props = ((tool.tool.get("function") or {}).get("parameters") or {}).get("properties") or {}
    # Common blueprint names identify the behavior of their action fields.
    # Other scripts require a locally configured signature.
    known = {"device on off", "entity on off", "multiple entities on off",
             "lights on off", "multiple area lights"}
    titles = {" ".join(words(tool.name.replace("_", " "))),
              " ".join(words(tool.friendly_name))}
    if not titles.intersection(known):
        return None
    if intent == "set" and "degrees" in units:
        return None
    value = "on" if intent == "set" and units else intent
    if value not in ("on", "off"):
        return None
    if "turn_on" in props and props["turn_on"].get("type") == "boolean":
        return {"turn_on": value == "on"}
    if "action" in props and value in (props["action"].get("enum") or []):
        return {"action": value}
    return None


def _field_unit(tool, field):
    if field in tool.field_units:
        return tool.field_units[field]
    key = " ".join(words(field)).replace(" ", "_")
    if any(k in key for k in ("color_temp", "temperatura_colore", "kelvin")):
        return "kelvin"
    if any(k in key for k in ("brightness", "percent", "dimmer", "luminosita", "luminosità")):
        return "percent"
    if "temperature" in key or "temperatura" in key or key == "temp":
        return "degrees"
    return None


def temperature_revision(text):
    """Parse a temperature fragment without guessing an action or a target."""
    normalized = unicodedata.normalize("NFC", text.strip()).casefold()
    match = _TEMPERATURE_REVISION.fullmatch(normalized)
    return match if match and not match["sign"] and math.isfinite(_quantity_value(match)) else None


def starts_with_value(text):
    """Recognize fragments whose unsupported values or units must stay literal."""
    normalized = unicodedata.normalize("NFC", text.strip()).casefold()
    prefix = _VALUE_PREFIX.match(normalized)
    if not prefix:
        return False
    actions, units = _intent(normalized)
    return not actions and bool(
        units or _UNIT_MARK.search(normalized) or _UNIT_WORDS.intersection(words(normalized))
        or not normalized[prefix.end():].strip(" .!?¿？؟"))


@dataclass(frozen=True)
class TemperatureCommand:
    text: str
    tool_id: str
    arguments: dict
    variables: dict
    field: str
    target: str
    label: str

    def revised(self, revision):
        if revision["sign"]:
            return None
        amount = revision["amount"]
        value = _quantity_value(revision)
        if not math.isfinite(value):
            return None
        if value == int(value):
            value = int(value)
        return replace(self, text=_DEGREES.sub(lambda _: amount, self.text, count=1),
                       arguments={**self.arguments, self.field: value},
                       variables={**self.variables, self.field: value})

    def validate(self, state):
        calls, issues = validate_proposals(state, self.text, [(self.tool_id, self.arguments)])
        if (issues or len(calls) != 1 or calls[0].tool_id != self.tool_id
                or calls[0].variables != self.variables):
            return None
        return calls[0]


def temperature_command(state, text, proposals, calls, targets):
    """Capture only the evidence needed to validate a later value revision."""
    if len(proposals) != 1 or len(calls) != 1 or len(targets) != 1:
        return None
    text = unicodedata.normalize("NFC", text).casefold()
    intents, units = _intent(text)
    if intents != {"set"} or set(units) != {"degrees"}:
        return None
    call = calls[0]
    tool = state.tools[call.tool_id]
    if _domains(tool) != {"climate"}:
        return None
    target = targets[0]
    target_fields = [field for field in tool.name_map if field in call.variables]
    if len(target_fields) != 1:
        return None
    target_field = target_fields[0]
    if (tool.field_kinds.get(target_field) not in {"area", "entity"}
            or target in getattr(state.geometry, "group_ids", ())
            or target in getattr(state.geometry, "group_members", {})):
        return None
    value_fields = [
        field for field, value in call.variables.items()
        if field not in tool.name_map and _field_unit(tool, field) == "degrees"
        and type(value) in (int, float)
    ]
    if len(value_fields) != 1:
        return None
    arguments = proposals[0][1]
    label = arguments[target_field]
    if isinstance(label, list):
        if len(label) != 1:
            return None
        label = label[0]
    label = next((name for name, ids in tool.name_map[target_field].items()
                  if target in ids and words(name) == words(label)), None)
    if not label:
        return None
    return TemperatureCommand(text, call.tool_id, deepcopy(arguments), deepcopy(call.variables),
                              value_fields[0], target, label)


def _domains(tool):
    if tool.capability_domains:
        return tool.capability_domains
    # Only recognized blueprint names establish built-in behavior.
    titles = {" ".join(words(tool.name.replace("_", " "))),
              " ".join(words(tool.friendly_name))}
    return {"light"} if titles.intersection({"lights on off", "multiple area lights"}) else set()


def _switch_action(tokens):
    return tokens[:2] in (["switch", "on"], ["switch", "off"])


def _requested_domains(tokens):
    if _switch_action(tokens):
        tokens = tokens[2:]
    result = set()
    for domain, names in {
        "light": {"luce", "luci", "lampada", "lampade", "light", "lights", "lamp", "lamps"},
        "climate": _CLIMATE_NOUNS | {"riscaldamento", "heating"},
        "switch": {"interruttore", "interruttori", "switch", "switches"},
        "cover": {"tapparella", "tapparelle", "cover", "covers"},
    }.items():
        if set(tokens).intersection(names):
            result.add(domain)
    return result


def _group_leaves(target, groups, seen=None):
    seen = set() if seen is None else seen
    if target in seen:
        raise ValueError("group-cycle")
    if target not in groups or not groups[target]:
        return {target}
    return set().union(*(_group_leaves(member, groups, seen | {target})
                         for member in groups[target]))


def validate_proposals(state, text, proposals, satellite=None, *, interpreted_hs=None):
    """Return mapped calls and reasons. Any reason blocks the entire request."""
    if not proposals:
        return [], ["no-tool-match"]
    if len(proposals) > 8:
        return [], ["too-many-calls"]
    if (any(name == studio_combo.SCRIPT for name, _ in proposals)
            or studio_combo.parse(text) is not None):
        return studio_combo.validate(state, text, proposals, interpreted_hs)
    if (any(name == light_levels.SCRIPT for name, _ in proposals)
            or light_levels.reserved(state, text)
            or (light_levels.enabled(state) and _PERCENT.search(text)
                and any(name in state.tools and "light" in _domains(state.tools[name])
                        for name, _ in proposals))):
        return light_levels.validate(state, text, proposals)
    shade = studio_palette.description(text)
    if shade or any(name == studio_palette.SCRIPT for name, _ in proposals):
        hs = studio_palette.PALETTE.get(shade, interpreted_hs)
        if (not shade or not studio_palette.valid_shade(shade, hs)
                or list(proposals) != [studio_palette.proposal(hs)]
                or any(type(proposals[0][1][key]) is not int for key in ("tonalita", "saturazione"))
                or not studio_white.allowed(state, text, None, catalog_aliases(state), words)):
            return [], ["invalid-studio-color"]
        # Hue and saturation are derived values, not numeric units in the speech.
        # Require a single exact name mapping without satellite disambiguation.
        name, args = proposals[0]
        call = map_tool_call(state.tools[name], args, None, state.geometry)
        if (not call.can_run or call.unresolved or call.ambiguous
                or call.variables != {**args, "target": BINDINGS["office"]}):
            return [], ["invalid-studio-color"]
        return [call], []
    white = studio_white.preset(text)
    if white is not None or any(name == studio_white.SCRIPT for name, _ in proposals):
        if (white is None or list(proposals) != [studio_white.proposal(white)]
                or type(proposals[0][1]["kelvin"]) is not int
                or not studio_white.allowed(state, text, white, catalog_aliases(state), words)):
            return [], ["invalid-studio-white"]
        # Then apply the normal action, selector, target and unit checks.
        text = f"imposta scrivania a {white} kelvin"
    intents, units = _intent(text)
    mentions, tokens = resolve_mentions(state, text, satellite)
    issues = []
    if "termosifone" in tokens:
        # Never let the microphone's area choose between homonymous rooms.
        satellite = None
        if intents & {"on", "off"} and (len(proposals) != 1 or proposals[0][0] != heating.CONTROL):
            return [], ["action-mismatch"]
    if len(proposals) == 1 and proposals[0][0] == heating.CONTROL:
        # HA also has an unrelated global relay named "Riscaldamento".
        # Only the complete room command makes that single word a noun.
        match = heating.heating_match(state, text, "it")
        if match and match.proposal == proposals[0]:
            mentions = [(a, b, targets) for a, b, targets in mentions
                        if not (tokens[a:b] == ["riscaldamento"]
                                and targets == {"switch.riscaldamento"})]
    if "degrees" in units:
        positions = _unit_word_positions(text)
        if any(positions.intersection(range(start, end)) for start, end, _ in mentions):
            return [], ["ambiguous-target"]
    requested_domains = _requested_domains(tokens)
    individual_lights = uses_individual_light_routes(state)
    from room_lights import match
    configured, named_route = match(state, text)
    if configured:
        if not named_route or list(proposals) != [named_route.proposal]:
            return [], ["target-granularity"]
        mentions = [(1, len(tokens), {named_route.target})]
    elif has_named_device_routes(state):
        named, named_route = named_device_request(state, text, catalog_aliases(state), words)
        if named:
            if named_route is None or list(proposals) != [named_route.proposal]:
                return [], ["target-granularity"]
            mentions = [(1, len(tokens), {named_route.target})]
        elif any(name in DEVICE_TOOL_TARGETS for name, _ in proposals):
            return [], ["target-granularity"]
    direct, route = (False, None) if configured else direct_light_request(state, text)
    if direct:
        if not route or len(proposals) != 1 or proposals[0] != route.proposal:
            return [], ["target-granularity"]
        if len(tokens) == 2:
            return validate_proposals(state, f"{tokens[0]} luce fuori", proposals, satellite)
        start, end, _ = mentions[0]
        mentions = [(start, end, {route.area})]
    # An explicitly spoken room qualifies the preceding device name and
    # takes precedence over the satellite's location.
    info = getattr(state, "hass_info", None)
    qualifier_indices = set()
    if info and state.geometry:
        qualified = []
        for start, end, ids in mentions:
            is_area = bool(ids) and all(target in info.areas for target in ids)
            if (is_area and qualified and start > 0
                    and tokens[start - 1] in {"in", "nel", "nello", "nella", "di"}
                    and any("." in target for target in qualified[-1][2])):
                previous_start, previous_end, previous_ids = qualified[-1]
                matches = {target for target in previous_ids
                           if state.geometry.area_of(target) in ids}
                if not matches:
                    issues.append("conflicting-location")
                qualified[-1] = (previous_start, previous_end, matches or previous_ids)
                qualifier_indices.update(range(start, end))
                continue
            qualified.append((start, end, ids))
        mentions = qualified
    narrowed = []
    for start, end, ids in mentions:
        if (info and start > 0 and tokens[start - 1] in {"in", "nel", "nello", "nella"}
                and any(target in info.areas for target in ids)):
            ids = {target for target in ids if target in info.areas}
        elif set(tokens).intersection({"luce", "luci", "lampada", "lampade", "light", "lights"}):
            lights = {target for target in ids if target.startswith("light.")}
            if lights:
                ids = lights
        if len(ids) > 1 and satellite and state.geometry:
            for hint, locate in ((satellite.area_id, state.geometry.area_of),
                                 (satellite.floor_id, state.geometry.floor_of)):
                nearby = {target for target in ids if hint and locate(target) == hint}
                if nearby:
                    ids = nearby
                if len(ids) == 1:
                    break
        narrowed.append((start, end, ids))
    mentions = narrowed
    if uncertain_command(text):
        issues.append("negated-or-conditional")
    if _conflicting_values(intents, units):
        issues.append("conflicting-actions")
    if not _valid_units(units, text):
        issues.append("unsupported-value")
    if "set" in intents and not units:
        issues.append("missing-unit")
    if any(len(ids) != 1 for _, _, ids in mentions):
        issues.append("ambiguous-target")
    expected = set().union(*(ids for _, _, ids in mentions)) if mentions else set()
    if info and expected.intersection(info.areas) and set(tokens).intersection(
        {"lampada", "dispositivo", "device", "lamp"}
    ):
        issues.append("target-granularity")
    if info and set(tokens).intersection(_SINGULAR_CLIMATE_NOUNS):
        # A singular climate device referred to by room can use an area script
        # only when that room contains exactly one known climate entity.
        entity_areas = getattr(state.geometry, "entity_areas", {})
        for area in expected.intersection(info.areas):
            climate_entities = {entity for entity, location in entity_areas.items()
                                if location == area and entity.startswith("climate.")}
            if len(climate_entities) != 1:
                issues.append("target-granularity")
        if (expected.intersection(info.floors)
                or expected.intersection(getattr(state.geometry, "group_ids", ()))
                or expected.intersection(getattr(state.geometry, "group_members", {}))):
            issues.append("target-granularity")
    if units and _uncovered_unit(text, mentions, tokens):
        issues.append("unsupported-value")
    covered = qualifier_indices | {i for start, end, _ in mentions for i in range(start, end)}
    named = set()
    calls = []
    actual = set()
    target_fields = []
    for name, args in proposals:
        tool = state.tools.get(name)
        if not tool or not isinstance(args, dict):
            issues.append("unknown-tool:" + str(name))
            continue
        props = ((tool.tool.get("function") or {}).get("parameters") or {}).get("properties") or {}
        # An explicitly spoken script name supports other existing scripts.
        script_words = words(tool.friendly_name or tool.name.replace("_", " "))
        if not script_words:
            script_words = words(tool.name.replace("_", " "))
        script_span = next((set(range(i, i + len(script_words)))
            for i in range(len(tokens) - len(script_words) + 1)
            if tokens[i:i+len(script_words)] == script_words), set())
        if script_span:
            named.update(script_span)
        if intents:
            intent = next(iter(intents)) if len(intents) == 1 else ""
            signature = _signature(tool, intent, units)
            if signature is None:
                issues.append("action-mismatch:" + name)
            elif signature:
                for field, value in signature.items():
                    if args.get(field) != value or type(args.get(field)) is not type(value):
                        issues.append("action-mismatch:" + field)
        elif not script_span:
            issues.append("missing-action")
        unknown_fields = set(args) - set(props)
        issues.extend("unknown-field:" + f for f in sorted(unknown_fields))
        # Normalize case only for known labels, retaining the tool's own map.
        normalized = dict(args)
        for field, mapping in tool.name_map.items():
            if field not in args:
                continue
            if not mapping:
                normalized.pop(field)
                issues.append("unresolved:" + field)
                continue
            def normalize_label(value):
                matches = [label for label in mapping if words(label) == words(value)]
                return matches[0] if len(matches) == 1 else value
            value = args[field]
            normalized[field] = ([normalize_label(v) for v in value] if isinstance(value, list)
                                 else normalize_label(value))
        # Resolve against the explicitly established targets. This prevents
        # a satellite hint from overriding a spoken room qualifier.
        restricted = {
            field: {label: [target for target in ids if target in expected
                            and (field not in tool.field_targets or target in tool.field_targets[field])]
                    for label, ids in mapping.items()}
            for field, mapping in tool.name_map.items()
        }
        call = map_tool_call(replace(tool, name_map=restricted), normalized, None, state.geometry)
        if name in heating.HEATING_TOOLS:
            if len(proposals) != 1 or not heating.valid_heat_request(name, call.variables):
                return [], ["unsupported-value"]
            if name == heating.CONTROL:
                request = heating.control_request(text)
                if not request or request[0] != call.variables.get("action"):
                    issues.append("action-mismatch")
            elif (intents != {"set"} or "degrees" not in units or
                  any(m["sign"] for m in _DEGREES.finditer(text.casefold()))):
                issues.append("unsupported-value")
        if call.missing_required or call.unresolved or call.ambiguous:
            issues.extend("missing:" + field for field in call.missing_required)
            issues.extend("unresolved:" + field for field in call.unresolved)
            issues.extend("ambiguous:" + field for field in call.ambiguous)
        fields = []
        for field in tool.name_map:
            value = call.variables.get(field)
            if value is not None:
                fields.append(field)
                for target in value if isinstance(value, list) else [value]:
                    actual.add(target)
                    for start, end, ids in mentions:
                        if target in ids and not named_route and not _spoken_alias_allowed(
                            state, tool, field, target, tuple(tokens[start:end]), info
                        ):
                            issues.append("alias-not-allowed:" + field)
        target_fields.append(fields)
        domains = _domains(tool)
        if "light" in domains and not direct and not isinstance(named_route, DirectLight):
            if name == "lights_on_off" and not fields and individual_lights:
                issues.append("target-granularity")
            for field in fields:
                kind = tool.field_kinds.get(field)
                if kind in {"area", "floor"}:
                    value = call.variables[field]
                    targets = value if isinstance(value, list) else [value]
                    if any(not area_light_request_allowed(state, text, target, kind) for target in targets):
                        issues.append("target-granularity")
        for field in fields:
            value = call.variables[field]
            for target in value if isinstance(value, list) else [value]:
                if "." in target and domains and target.split(".", 1)[0] not in domains:
                    issues.append("tool-domain-mismatch")
                if individual_lights and target.startswith("light.") and info:
                    entity = info.entities.get(target)
                    catalog = info.catalog_entities.get(target)
                    if entity is None:
                        issues.append("target-granularity")
                    elif target == _CORRIDOR_GROUP:
                        if not named_route or named_route.target != target:
                            issues.append("target-granularity")
                    elif (entity.platform == "group" or (catalog and catalog.platform == "group")
                          or target in getattr(state.geometry, "group_ids", ())
                          or target in getattr(state.geometry, "group_members", {})):
                        from fast_intents import _complete_light_group
                        if not state.geometry or not _complete_light_group(state, target):
                            issues.append("target-granularity")
        if requested_domains:
            titles = {" ".join(words(tool.name.replace("_", " "))),
                      " ".join(words(tool.friendly_name))}
            generic_entity = bool(titles.intersection(
                {"device on off", "entity on off", "multiple entities on off"}))
            for domain in requested_domains:
                targets = [target for field in fields
                           for target in (call.variables[field] if isinstance(call.variables[field], list)
                                          else [call.variables[field]])]
                entity_targets_match = bool(targets) and all(
                    "." in target and target.split(".", 1)[0] == domain for target in targets)
                if domain not in domains and not (generic_entity and entity_targets_match):
                    issues.append("tool-domain-mismatch:" + domain)
                if any("." in target and target.split(".", 1)[0] != domain for target in targets):
                    issues.append("tool-domain-mismatch:" + domain)
        # Match numeric units to trusted selector metadata or known field names.
        signature = (_signature(tool, next(iter(intents)), units) or {}) if intents else {}
        for field, value in call.variables.items():
            if field in tool.name_map:
                continue
            unit = _field_unit(tool, field)
            if field in signature and type(signature[field]) is type(value) and signature[field] == value:
                if field == "luminosita" and unit != "percent":
                    issues.append("unit-mismatch:" + field)
                continue
            if unit and isinstance(value, (int, float)) and not isinstance(value, bool):
                if units.get(unit) != [value]:
                    issues.append("unit-mismatch:" + field)
            elif intents:
                issues.append("unconfirmed-parameter:" + field)
            else:
                value_words = words(value)
                available = [tokens[i] for i in range(len(tokens))
                             if i not in covered and i not in named]
                if not value_words or not any(
                    available[i:i+len(value_words)] == value_words
                    for i in range(len(available) - len(value_words) + 1)
                ):
                    issues.append("unconfirmed-parameter:" + field)
        calls.append(call)
    if not intents and named:
        consumed = set(covered) | named
        for call in calls:
            tool = state.tools[call.tool_id]
            for field, value in call.variables.items():
                if field in tool.name_map or not isinstance(value, (str, int, float)):
                    continue
                value_words = words(value)
                if value_words:
                    for i in range(len(tokens) - len(value_words) + 1):
                        if tokens[i:i+len(value_words)] == value_words:
                            consumed.update(range(i, i + len(value_words)))
        extra = [word for i, word in enumerate(tokens)
                 if i not in consumed and word not in _FILLER]
        if extra:
            issues.append("unrecognized-words:" + " ".join(extra))
    if intents:
        # Unrecognized words in a control request can be a mistranscribed target.
        # Remove units and known alias spans before checking the remaining words.
        remaining = set(range(len(tokens))) - covered - named - _unit_word_positions(text)
        extra = [tokens[i] for i in sorted(remaining)
                 if tokens[i] not in _FILLER]
        if extra:
            issues.append("unrecognized-words:" + " ".join(extra))
    if intents and not expected and not (
        satellite and satellite.area_id and all(
            c.tool_id == "lights_on_off" for c in calls
        ) and calls
    ):
        issues.append("missing-target")
    if actual != expected:
        issues.append("target-mismatch" if expected else "missing-target")
    if expected and not actual:
        issues.append("ineligible-target")
    if units:
        # A requested unit must be represented by a proposed field.
        for call in calls:
            tool = state.tools[call.tool_id]
            for unit, values in units.items():
                if not any(_field_unit(tool, field) == unit and value in values
                           for field, value in call.variables.items()
                           if field not in tool.name_map and isinstance(value, (int, float))
                           and not isinstance(value, bool)):
                    issues.append("missing-unit:" + unit)
    if issues:
        return calls, list(dict.fromkeys(issues))
    # Different target granularities can affect the same physical entities.
    # Check the whole plan before allowing any call to be dispatched.
    geometry = state.geometry
    groups = getattr(geometry, "group_members", {}) if geometry else {}
    group_ids = getattr(geometry, "group_ids", set()) if geometry else set()
    entity_areas = getattr(geometry, "entity_areas", {}) if geometry else {}
    area_floors = getattr(geometry, "area_floors", {}) if geometry else {}

    def footprint(target, kind):
        if kind == "entity":
            leaves = _group_leaves(target, groups)
            complete = all(leaf in entity_areas and entity_areas[leaf] is not None
                           and not (leaf in group_ids and not groups.get(leaf)) for leaf in leaves)
            return leaves, complete
        areas = ({target} if kind == "area" and target in area_floors else
                 {a for a, floor in area_floors.items() if floor == target}
                 if kind == "floor" else set())
        members = {e for e, area in entity_areas.items() if area in areas}
        leaves = set().union(*(_group_leaves(e, groups) for e in members)) if members else set()
        complete = bool(areas and members) and not any(
            e in group_ids and not groups.get(e) for e in leaves)
        return leaves, complete

    try:
        scopes = []
        for i, call in enumerate(calls):
            tool = state.tools[call.tool_id]
            for field in target_fields[i]:
                kind = tool.field_kinds.get(field)
                values = call.variables[field]
                for target in values if isinstance(values, list) else [values]:
                    for previous_kind, previous_target in scopes:
                        if not kind or not previous_kind or kind == previous_kind:
                            continue
                        left, left_known = footprint(target, kind)
                        right, right_known = footprint(previous_target, previous_kind)
                        if left & right:
                            return calls, ["conflicting-overlap"]
                        if not left_known or not right_known:
                            return calls, ["unproven-scope-overlap"]
                    scopes.append((kind, target))
    except ValueError:
        return calls, ["group-cycle"]
    # Deduplicate identical calls and explicitly declared group/member overlaps.
    groups = getattr(state.geometry, "group_members", {}) if state.geometry else {}
    try:
        # A group call covers only its declared members with identical non-target
        # parameters. Conflicting overlapping calls are rejected.
        result = []
        covered_leaves = {}
        order = sorted(range(len(calls)), key=lambda i: -sum(
            len(_group_leaves(t, groups)) for f in target_fields[i]
            for t in (calls[i].variables[f] if isinstance(calls[i].variables[f], list)
                      else [calls[i].variables[f]])))
        for i in order:
            call = calls[i]
            fields = target_fields[i]
            signature = (("tool", call.tool_id),) + tuple(sorted(
                (k, repr(v)) for k, v in call.variables.items() if k not in fields))
            if not fields:
                signature = (("script", call.tool_id),) + signature
                if any(c.tool_id == call.tool_id and c.variables == call.variables for c in result):
                    continue
            for field in fields:
                original = call.variables[field]
                values = original if isinstance(original, list) else [original]
                kept = []
                for target in values:
                    leaves = _group_leaves(target, groups)
                    overlap = leaves.intersection(covered_leaves)
                    if any(covered_leaves[leaf] != signature for leaf in overlap):
                        return calls, ["conflicting-overlap"]
                    if overlap and overlap != leaves:
                        return calls, ["partial-group-overlap"]
                    if not overlap:
                        kept.append(target)
                        covered_leaves.update({leaf: signature for leaf in leaves})
                if isinstance(original, list):
                    call.variables[field] = kept
                elif kept:
                    call.variables[field] = kept[0]
                else:
                    call.variables.pop(field, None)
            if fields and not any(call.variables.get(f) for f in fields):
                continue
            if required_fields(state.tools[call.tool_id]) - set(call.variables):
                return calls, ["missing-after-dedup"]
            result.append(call)
        return result, []
    except ValueError:
        return calls, ["group-cycle"]

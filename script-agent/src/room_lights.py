"""Local room preferences. A spoken shortcut never grants access to a device."""
from script_bindings import BINDINGS, SECOND
import copy
from dataclasses import replace
import re
import unicodedata

from action_validation import (DirectLight, _single_light_route, catalog_aliases,
                               direct_light_request, uses_individual_light_routes, words)
from alias_language import safe_alias
from named_devices import (_MAIN_LIGHTS, _FLOOR_LAMP, _VERANDA_LIGHT, _STUDIO_LIGHT,
                           _HOBBY_LIGHT, _main_light_request, locative_light_conflicts,
                           locative_light_room)

_OUTSIDE = BINDINGS["outside"]
# Veranda and floor lamp keep their own explicit commands, even when selected
# as the primary lamp of their respective rooms.
_SECONDARY = {_VERANDA_LIGHT, _FLOOR_LAMP}
_DEFAULTS = {}
_NAMED = {}
for _alias, (_, _, _area, _target, _) in _MAIN_LIGHTS.items():
    _NAMED.setdefault(_target, (_area, _alias))
    if _target not in _SECONDARY:
        _DEFAULTS.setdefault(_area, (_target, []))[1].append(_alias)
_DEFAULTS["luce_fuori"] = (_OUTSIDE, ["fuori", "esterno"])
_ARTICLES = {"il", "lo", "la", "gli", "le", "i"}
_RESERVED = {"luce", "luci", "lampada", "lampade", "led", "sonoff", "relè", "relay", "valvola",
             "riscaldamento", "termosifone", "ventola", "temperatura", "umidità", "gradi",
             "clima", "condizionatore", "sensore", "timer", "spesa", "luminosità"}


def _clean(value):
    if not isinstance(value, str) or not safe_alias(value):
        raise ValueError("Remove any commands or negations from the name.")
    value = " ".join(unicodedata.normalize("NFC", value).casefold().split())
    if (len(value) > 48 or not re.fullmatch(r"[^\W\d_]+(?: [^\W\d_]+)*", value)
            or value.split()[0] in _ARTICLES or set(value.split()) & _RESERVED):
        raise ValueError("Omit leading articles, device types and commands.")
    return value


def _aliases(values):
    if not isinstance(values, list) or not 1 <= len(values) <= 12:
        raise ValueError("Choose one to twelve short names for the room.")
    result = [_clean(x) for x in values]
    if len(set(result)) != len(result):
        raise ValueError("Duplicate short name.")
    return result


def _entries(state):
    return getattr(getattr(state, "overrides", None), "room_lights", {}) or {}


def infer_shortcuts(state):
    """Reuse existing validated routes for additional, unambiguous HA area names."""
    info = state.hass_info
    result = {}
    for area, room in info.areas.items():
        if area in _entries(state) or area == "generali":
            continue
        lights = [k for k, e in info.entities.items() if e.area_id == area and e.domain == "light"]
        target, known = _DEFAULTS.get(area, (None, []))
        if not target and len(lights) == 1:
            target = lights[0]
        if target not in lights:
            continue
        for label in state.overrides.names.names_for("area", area, room.names):
            try:
                name = _clean(label)
            except ValueError:
                continue
            if name in known or name in _MAIN_LIGHTS or name in _DEFAULTS["luce_fuori"][1]:
                continue
            result.setdefault(name, []).append((area, {"target": target, "aliases": [name]}))
    return result


def inferred(state):
    cached = getattr(state, "assist_index", None)
    if (cached and cached[0] is state.tools and cached[1] is state.hass_info
            and cached[2] is state.overrides and cached[3] == state.configuration_revision):
        return cached[5]
    return {}


def reserved_shortcut_area(state, label):
    """Find the area that owns a built-in or configured lamp shortcut."""
    tokens = tuple(words(label))
    room = locative_light_room(tokens)
    if not room:
        room = tokens[1:] if tokens and tokens[0] in _ARTICLES else tokens
        if room and room[0] in {"luce", "luci", "lampada", "lampade", "lampadina", "lampadine", "led"}:
            room = room[1:]
        if room and room[0] in {"di", "del", "della", "dello", "in", "nel", "nella", "nello"}:
            room = room[1:]
    name = " ".join(room)
    if uses_individual_light_routes(state):
        if name in _MAIN_LIGHTS:
            return _MAIN_LIGHTS[name][2]
        if name in _DEFAULTS["luce_fuori"][1]:
            return "luce_fuori"
    return next((area for area, entry in _entries(state).items()
                 if isinstance(entry, dict) and isinstance(entry.get("aliases"), list)
                 and name in entry["aliases"]), None)


def _check_name(state, area, name, catalog):
    if name in _MAIN_LIGHTS:
        _, _, original, lamp, _ = _MAIN_LIGHTS[name]
        if area != original or lamp in _SECONDARY:
            raise ValueError(f"“{name}” already identifies another room or light.")
    if name in _DEFAULTS["luce_fuori"][1] and area != "luce_fuori":
        raise ValueError("Reserved for the outdoor light.")
    for key, entry in _entries(state).items():
        if key != area and isinstance(entry, dict) and isinstance(entry.get("aliases"), list):
            if name in entry["aliases"]:
                raise ValueError(f"Another room already uses “{name}”.")
    room = tuple(name.split())
    if (set(catalog.get(room, ())) - {area} or any(catalog.get((a, *room)) for a in _ARTICLES)
            or any(locative_light_room(label) == room for label in catalog)):
        raise ValueError(f"“{name}” matches another name in Home Assistant.")
    # Never mask a qualified request such as "scrivania in studio". Keep
    # approved compound room names (e.g. Studio Hobby) as complete names.
    # A complete ordinal area alias ("second study") may contain another
    # area's name. Do not waive collisions with entities or user shortcuts.
    ordinal = (catalog.get(room) == {area}
               and room[0] in {"second", "third", "secondo", "seconda", "terzo", "terza"})
    if name not in _DEFAULTS.get(area, (None, []))[1]:
        for start in range(len(room)):
            for end in range(start + 1, len(room) + 1):
                part = room[start:end]
                if part == room:
                    continue
                label = " ".join(part)
                ids = catalog.get(part, set())
                shortcut = any(other != area and isinstance(entry, dict)
                               and isinstance(entry.get("aliases"), list) and label in entry["aliases"]
                               for other, entry in _entries(state).items())
                builtin = _MAIN_LIGHTS.get(label)
                outside = label in _DEFAULTS["luce_fuori"][1]
                if ordinal and start == 1 and end == len(room):
                    if (len(ids) == 1 and next(iter(ids)) in state.hass_info.areas
                            and not shortcut and not outside
                            and (not builtin or builtin[2] in ids and builtin[3] not in _SECONDARY)):
                        continue
                if ids - {area} or builtin or outside or shortcut:
                    raise ValueError(f"“{name}” contains an existing name, “{label}”.")


def _route(state, area, target, verb, catalog, shortcut):
    info = state.hass_info
    if not isinstance(target, str) or area not in info.areas:
        return None
    entity = info.entities.get(target)
    if not entity or entity.area_id != area or entity.entity_id != target or entity.domain != "light":
        return None
    if target in _NAMED:
        pinned_area, key = _NAMED[target]
        if area != pinned_area:
            return None
        _, route = _main_light_request(state, key.split(), "on" if verb == "accendi" else "off",
                                       catalog, words)
        return route if route and route.target == target else None
    if target == _OUTSIDE:
        if area != "luce_fuori":
            return None
        _, route = direct_light_request(state, f"{verb} luce fuori")
    else:
        # Only a new area with one light in the entire inventory can reuse
        # the existing area script. Never offer individual group members.
        if (area in _DEFAULTS or area == "generali" or entity.platform == "group"
                or any(target in children for children in state.geometry.group_members.values())):
            return None
        name = tuple(words(info.areas[area].name))
        if not name or catalog.get(name) != {area}:
            return None
        route = _single_light_route(state, name, {area}, 100 if verb == "accendi" else 0,
                                    allow_area_name=True)
    if not route or route.light != target or route.area != area:
        return None
    return replace(route, shortcut=shortcut)


def match(state, text, *, exact_name=None):
    """Match complete room shortcuts and singular locative light requests."""
    entries = _entries(state)
    automatic = inferred(state)
    if not entries and not automatic:
        return False, None
    normalized = " ".join(unicodedata.normalize("NFC", text).casefold().split())
    parts = words(normalized)
    if len(parts) < 2 or parts[0] not in ("accendi", "spegni"):
        return False, None
    verb = parts[0]
    phrase = parts[1:]
    location = locative_light_room(phrase)
    noun = phrase[1:] if phrase[0] == "la" else phrase
    if (not location and len(noun) > 2 and noun[0] == "luce"
            and noun[1] in {"del", "della", "dello", "di"} and " ".join(noun[2:]) not in _MAIN_LIGHTS):
        location = tuple(noun[2:])
    name = " ".join(location or (phrase[1:] if phrase[0] in _ARTICLES else phrase))
    hits = list(automatic.get(name, ()))
    for area, entry in entries.items():
        values = entry.get("aliases") if isinstance(entry, dict) else None
        if name in _DEFAULTS.get(area, (None, []))[1] or isinstance(values, list) and name in values:
            hits.append((area, entry))
    if not hits:
        return False, None
    if len(hits) != 1 or not re.fullmatch(r"[\w ]+[.!]?", normalized):
        return True, None
    area, entry = hits[0]
    if exact_name is not None and exact_name != name:
        return True, None
    try:
        if not isinstance(entry, dict) or name not in _aliases(entry.get("aliases")):
            return True, None
        catalog = catalog_aliases(state)
        _check_name(state, area, name, catalog)
    except ValueError:
        return True, None
    route = _route(state, area, entry.get("target"), verb, catalog, name)
    if route and location and locative_light_conflicts(phrase, catalog) - {entry["target"]}:
        return True, None
    return True, route


def _options(state, area, catalog):
    options = []
    for key, entity in state.hass_info.entities.items():
        if entity.area_id != area or entity.domain != "light":
            continue
        if _route(state, area, key, "accendi", catalog, ""):
            label = {_STUDIO_LIGHT: "Scrivania", _HOBBY_LIGHT: "Lampadina " + SECOND.title()}.get(key, entity.name)
            options.append({"id": key, "name": label})
    return sorted(options, key=lambda x: (x["name"].casefold(), x["id"]))


def view(state):
    """Return admin-only choices filtered by the same checks as voice commands."""
    rooms = []
    catalog = catalog_aliases(state)
    entries = _entries(state)
    for area, room in state.hass_info.areas.items():
        options = _options(state, area, catalog)
        custom = area in entries
        if not options and not custom and area not in _DEFAULTS:
            continue
        target, aliases = _DEFAULTS.get(area, (None, []))
        reason = ""
        if custom:
            entry = entries[area]
            try:
                if not isinstance(entry, dict):
                    raise ValueError("Invalid settings. Reset this room.")
                target = entry.get("target")
                if not isinstance(target, str):
                    target = None
                    raise ValueError("Invalid settings. Reset this room.")
                aliases = _aliases(entry.get("aliases"))
                for name in aliases:
                    _check_name(state, area, name, catalog)
            except ValueError as exc:
                reason = str(exc)
        elif not aliases:
            try:
                aliases = [_clean(room.name)]
            except ValueError:
                aliases = []
        if not custom:
            aliases = list(aliases)
            for label, candidates in inferred(state).items():
                if len(candidates) == 1 and candidates[0][0] == area:
                    if label not in aliases:
                        aliases.append(label)
                    target = target or candidates[0][1]["target"]
        if target and target not in {opt["id"] for opt in options}:
            reason = "Selected light unavailable. Check the catalog or select a different light."
        if not options:
            reason = "No authorized light controls in this room."
        rooms.append(dict(id=area, name=room.name, aliases=aliases, target=target, custom=custom,
                          options=options, reason=reason))
    return dict(revision=state.configuration_revision, rooms=sorted(rooms, key=lambda r: r["name"].casefold()))


def candidate(state, preview):
    result = copy.deepcopy(state.overrides)
    area = preview["area"]
    if preview["reset"]:
        result.room_lights.pop(area, None)
    else:
        result.room_lights[area] = {"target": preview["target"], "aliases": list(preview["aliases"])}
    return result


def proposal(state, change):
    """Rebuild the complete preview from the current catalog, including on confirmation."""
    if not isinstance(change, dict):
        raise ValueError("Invalid change.")
    area = change.get("area")
    room = next((r for r in view(state)["rooms"] if r["id"] == area), None)
    if room is None:
        raise ValueError("Room unavailable.")
    options = {o["id"]: o["name"] for o in room["options"]}
    reset = change.get("reset") is True
    if reset:
        if not room["custom"]:
            raise ValueError("This room already uses default settings.")
        target, names = _DEFAULTS.get(area, (None, []))
    else:
        target = change.get("target")
        names = _aliases(change.get("aliases"))
        if not isinstance(target, str) or target not in options:
            raise ValueError("Select an authorized light in the same room.")
        catalog = catalog_aliases(state)
        for name in names:
            _check_name(state, area, name, catalog)
    preview = dict(area=area, area_name=room["name"], reset=reset,
                   target=target, target_name=options.get(target), aliases=names,
                   previous_target=room["target"], previous_target_name=options.get(room["target"]),
                   previous_aliases=room["aliases"],
                   commands=[f"{verb} {name}" for name in names for verb in ("Accendi", "Spegni")]
                   if target in options else [])
    if not reset:
        check = copy.copy(state)
        check.overrides = candidate(state, preview)
        from action_validation import validate_proposals
        for command in preview["commands"]:
            _, route = match(check, command)
            if not route or validate_proposals(check, command, [route.proposal])[1]:
                raise ValueError(f"Check “{command}”. It must match one authorized action.")
    return preview

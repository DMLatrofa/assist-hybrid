"""Routes for individual lights and the bathroom fan."""
from script_bindings import BINDINGS, SECOND, VARIANT

import re
import unicodedata
from dataclasses import dataclass


_LIGHTS = "script_agent_luci_singole"
_KITCHEN_LIGHT = BINDINGS["kitchen"]
_SALON_LIGHT = BINDINGS["living"]
_BEDROOM_LIGHT = BINDINGS["bedroom"]
_BATH_LIGHT = BINDINGS["bathroom"]
_VERANDA_LIGHT = BINDINGS["veranda"]
_FLOOR_LAMP = "light.luce_salone"
_STUDIO_LIGHT = BINDINGS["office"]
_SWITCH = "switch.luce_studio"
_WALL_ENTITIES = {
    _SWITCH, "switch.luce_studio_network_led", "switch.luce_studio_detach_relay",
    "switch.luce_studio_turbo_mode", "button.luce_studio_identify",
    "select.luce_studio_external_trigger_mode", "select.luce_studio_power_on_behavior",
    "binary_sensor.luce_studio_opening", "update.luce_studio_firmware",
}
_STUDIO_TOOL = BINDINGS["office_script"]
_HOBBY_LIGHT = BINDINGS["second_office"]
_HOBBY_ROOM = SECOND
_HOBBY_VARIANT = tuple(VARIANT.split())
_CORRIDOR_GROUP = "light.led_corridoio"
# A short room command controls one named light or the verified corridor group.
# The two multi-light areas also contain a floor lamp and a veranda light.
_MAIN_LIGHTS = {
    "salone": ("il", "del", "soggiorno", _SALON_LIGHT, "luce salone"),
    "soggiorno": ("il", "del", "soggiorno", _SALON_LIGHT, "luce salone"),
    "cucina": ("la", "della", "cucina", _KITCHEN_LIGHT, "luce cucina"),
    "camera": ("la", "della", "camera_da_letto", _BEDROOM_LIGHT, "luce camera da letto"),
    "camera da letto": ("la", "della", "camera_da_letto", _BEDROOM_LIGHT, "luce camera da letto"),
    "bagno": ("il", "del", "bagno", _BATH_LIGHT, "luce bagno"),
    "veranda": ("la", "della", "cucina", _VERANDA_LIGHT, "luce veranda"),
    "piantana": ("la", "della", "soggiorno", _FLOOR_LAMP, "luce piantana"),
    "studio": ("lo", "dello", "studio", _STUDIO_LIGHT, "scrivania"),
    _HOBBY_ROOM: ("lo", "dello", SECOND.replace(" ", "_"), _HOBBY_LIGHT, BINDINGS["second_label"]),
    "corridoio": ("il", "del", "corridoio", _CORRIDOR_GROUP, "led corridoio"),
}
DEVICE_TOOL_TARGETS = {
    _LIGHTS: frozenset({
        _SALON_LIGHT,
        _KITCHEN_LIGHT,
        _BEDROOM_LIGHT,
        _VERANDA_LIGHT,
        _FLOOR_LAMP,
        _CORRIDOR_GROUP,
        _HOBBY_LIGHT,
        _BATH_LIGHT,
    }),
    "script_agent_ventola_bagno": frozenset({"switch.ventola_bagno"}),
}
_ACTIONS = {"accendi": "on", "spegni": "off"}
_LOCATIVES = {"in", "nel", "nello", "nella"}
_LAMP_NOUNS = {"luce", "lampada", "lampadina"}
_AUXILIARY_DOMAINS = {"binary_sensor", "button", "event", "number", "select", "sensor", "update"}
_CONFIG_SWITCH = re.compile(r"_(?:network_led|detach_relay|turbo_mode)(?:_\d+)?$")
_CORRIDOR_MEMBERS = {BINDINGS["hall_a"], BINDINGS["hall_b"]}


def locative_light_room(phrase):
    """Extract the room from a lamp phrase or a verified 'in cucina' shortcut."""
    if phrase and phrase[0] == "in":
        room = " ".join(phrase[1:])
        if room in _MAIN_LIGHTS and room not in ("veranda", "piantana"):
            return tuple(phrase[1:])
    noun = tuple(phrase[1:] if phrase and phrase[0] == "la" else phrase)
    if len(noun) >= 3 and noun[0] in _LAMP_NOUNS and noun[1] in _LOCATIVES:
        return noun[2:]
    return ()


def locative_light_conflicts(phrase, aliases):
    """Keep distinct aliases which overlap the lamp phrase or its location."""
    if phrase[0] == "in":
        # The bare room is checked separately against its area.
        return set(aliases.get(tuple(phrase), ()))
    noun = tuple(phrase[1:] if phrase[0] == "la" else phrase)
    return set().union(*(aliases.get(key, ()) for key in {tuple(phrase), noun, noun[1:]}))


def _parameters(tool):
    return (tool.tool.get("function") or {}).get("parameters") or {}


def restrict_device_tool(tool):
    """Keep only approved IDs already admitted by the exposed entity selector."""
    allowed = DEVICE_TOOL_TARGETS.get(tool.name)
    if allowed is None:
        return tool
    params = _parameters(tool)
    properties = params.get("properties") or {}
    target_schema = properties.get("target", {})
    action_schema = properties.get("action", {})
    if (set(properties) != {"target", "action"} or tool.field_kinds.get("target") != "entity"
            or target_schema.get("type") != "string" or action_schema.get("type") != "string"
            or not {"on", "off"} <= set(action_schema.get("enum") or [])):
        return tool

    targets = list(dict.fromkeys(target for target in tool.field_targets.get("target", ())
                                if target in allowed))
    mapping = {}
    for label, ids in tool.name_map.get("target", {}).items():
        filtered = list(dict.fromkeys(target for target in ids if target in targets))
        if filtered:
            mapping[label] = filtered
    tool.name_map["target"] = mapping
    tool.field_targets["target"] = targets
    target_schema["enum"] = sorted(mapping)
    action_schema["enum"] = ["on", "off"]
    params["required"] = ["target", "action"]
    tool.intent_actions = {value: {"action": value} for value in _ACTIONS.values()}
    tool.capability_domains = {next(iter(allowed)).split(".", 1)[0]}
    return tool


@dataclass(frozen=True)
class NamedDeviceRoute:
    target: str
    tool: str
    label: str
    action: str

    @property
    def proposal(self):
        return self.tool, {"target": self.label, "action": self.action}


def _has_exact_adapter(tool, domain):
    params = _parameters(tool)
    fields = params.get("properties") or {}
    return (set(fields) == {"target", "action"} and set(params.get("required") or ()) == set(fields)
            and tool.field_kinds.get("target") == "entity"
            and set(tool.name_map) == {"target"}
            and fields["target"].get("type") == "string" and fields["action"].get("type") == "string"
            and set(fields["action"].get("enum") or ()) == set(_ACTIONS.values())
            and tool.capability_domains == {domain}
            and tool.intent_actions == {value: {"action": value} for value in _ACTIONS.values()})


def _hidden_wall_device(info, ids):
    """The device name also labels the ZHA switch's diagnostic entities."""
    switch = info.catalog_entities.get(_SWITCH)
    if not switch or not switch.device_id or _SWITCH not in ids or not ids <= _WALL_ENTITIES:
        return False
    for key in ids:
        entity = info.catalog_entities.get(key)
        if (key in info.entities or not entity or entity.entity_id != key
                or entity.device_id != switch.device_id or entity.platform != "zha"
                or entity.area_id != "generali"):
            return False
    return True


def _safe_alias(state, target, ids):
    info = state.hass_info
    entity = info.entities.get(target)
    geometry = state.geometry
    if not entity or entity.entity_id != target:
        return False
    if target == _CORRIDOR_GROUP:
        from fast_intents import _complete_light_group
        if (set(geometry.group_members.get(target, ())) != _CORRIDOR_MEMBERS
                or not _complete_light_group(state, target, pinned_members=_CORRIDOR_MEMBERS)):
            return False
    elif entity.platform == "group" or target in geometry.group_ids or target in geometry.group_members:
        return False
    catalog = info.catalog_entities.get(target)
    if catalog and (catalog.entity_id != target or catalog.platform != entity.platform
                    or catalog.area_id != entity.area_id or catalog.device_id != entity.device_id):
        return False
    extra_ids = ids - {target}
    if not extra_ids:
        return True
    if not entity.device_id or not entity.area_id:
        return False
    relays = 0
    for other in extra_ids:
        extra = info.catalog_entities.get(other)
        if (other in info.areas or other in info.floors or not extra or extra.entity_id != other
                or extra.platform == "group" or other in geometry.group_ids or other in geometry.group_members
                or extra.device_id != entity.device_id or extra.area_id != entity.area_id):
            return False
        if other in info.entities:
            exposed = info.entities[other]
            # The kitchen light and its one exposed backing switch have
            # the same HA device and name. Only the light can be selected.
            backing_switch = (target == _KITCHEN_LIGHT and other == BINDINGS["kitchen_relay"]
                              and entity.platform == "switch_as_x"
                              and exposed.platform == extra.platform == "zha")
            if ((not backing_switch and extra.domain not in {"sensor", "binary_sensor"})
                    or exposed.entity_id != other or exposed.device_id != entity.device_id
                    or exposed.area_id != entity.area_id):
                return False
        # ZBMINIR2 exposes these settings under the parent device name.
        # They must be unexposed and on this exact device and in this room.
        if extra.domain == "switch" and _CONFIG_SWITCH.search(other):
            continue
        if extra.domain == "switch" and entity.domain == "light":
            relays += 1
        elif extra.domain not in _AUXILIARY_DOMAINS:
            return False
    return relays <= 1


def _main_light_request(state, phrase, action, aliases, split_words):
    """Reserve only exact short forms, even when their lamp is no longer available."""
    variant = tuple(phrase[-2:]) == _HOBBY_VARIANT
    if variant:
        room, rule = _HOBBY_ROOM, _MAIN_LIGHTS[_HOBBY_ROOM]
    else:
        room, rule = next(((name, rule) for name, rule in _MAIN_LIGHTS.items()
                           if phrase[-len(name.split()):] == name.split()), (None, None))
    if not rule:
        return False, None
    article, prep, area, target, name = rule
    label = tuple(name.split())
    room = tuple(room.split())
    forms = {room, (article, *room), ("luce", *room), ("la", "luce", *room),
             ("luce", prep, *room), ("la", "luce", prep, *room)}
    if target == _CORRIDOR_GROUP:
        # The entire noun phrase must describe the pinned group. Never strip
        # modifiers such as "porta" or "ripostiglio" from a child's name.
        for noun in ("luce", "la luce", "luci", "le luci", "led", "il led", "i led"):
            for link in ((), (prep,), ("in",), ("nel",)):
                forms.add((*noun.split(), *link, *room))
    canonical_phrase = (*phrase[:-2], *room) if variant else tuple(phrase)
    locative = locative_light_room(canonical_phrase) == room
    if canonical_phrase not in forms and not locative:
        return False, None
    entity = state.hass_info.entities.get(target)
    tool_name = _STUDIO_TOOL if target == _STUDIO_LIGHT else _LIGHTS
    tool = state.tools.get(tool_name)
    if (not entity or entity.area_id != area or area not in state.hass_info.areas
            or not tool or tool.name != tool_name or not _has_exact_adapter(tool, "light")
            or target not in tool.field_targets.get("target", ())):
        return True, None
    # Studio uses an existing local alias and its own single-lamp script.
    # A renamed or removed alias must not silently switch to another script.
    if target == _STUDIO_LIGHT:
        names = getattr(getattr(state, "overrides", None), "names", None)
        if (not names or set(tool.field_targets["target"]) != {target}
                or not any(tuple(split_words(n)) == label for n in
                           names.names_for("entity", target, entity.names, tool_name, "target"))):
            return True, None
    elif not any(tuple(split_words(n)) == label for n in entity.names):
        return True, None
    labels = [name for name, ids in tool.name_map["target"].items()
              if tuple(split_words(name)) == label and ids == [target]]
    if len(labels) != 1:
        return True, None
    # Only the bare room word may double as its matching area.
    conflicts = set(aliases.get(room, ())) - {area}
    if target in {_CORRIDOR_GROUP, _STUDIO_LIGHT}:
        # A separate wall switch can own "luci corridoio" or "luce studio".
        # Reserve that phrase without disabling the other commands.
        spoken = tuple(phrase)
        forms = {spoken, (article, *room)}
        if spoken[0] in {"il", "i", "la", "le", "lo"}:
            forms.add(spoken[1:])
    for key in (forms | {label}) - {room}:
        ids = set(aliases.get(key, ()))
        # "Luce studio" also names a hidden wall device. Apply the same
        # identity checks as for colour and dimming only to that exact noun.
        if (target == _STUDIO_LIGHT and key == ("luce", "studio")
                and _hidden_wall_device(state.hass_info, ids - {target})):
            continue
        conflicts.update(ids)
    if locative:
        conflicts.update(locative_light_conflicts(canonical_phrase, aliases))
    if variant:
        # Keep catalog collisions for the spoken and canonical spellings.
        conflicts.update(set(aliases.get(_HOBBY_VARIANT, ())) - {area})
        for form in forms - {room}:
            conflicts.update(aliases.get((*form[:-2], *_HOBBY_VARIANT), ()))
        if locative:
            conflicts.update(locative_light_conflicts(phrase, aliases))
    if not _safe_alias(state, target, conflicts):
        return True, None
    return True, NamedDeviceRoute(target, tool_name, labels[0], action)


def has_named_device_routes(state):
    return _STUDIO_TOOL in state.tools or bool(DEVICE_TOOL_TARGETS.keys() & state.tools.keys())


def named_device_request(state, text, aliases, split_words):
    """Return whether the complete phrase refers to these adapters and a safe route."""
    tools = [(name, state.tools[name]) for name in DEVICE_TOOL_TARGETS if name in state.tools]
    if not has_named_device_routes(state) or not getattr(state, "hass_info", None) or not state.geometry:
        return False, None
    normalized = " ".join(unicodedata.normalize("NFC", text).casefold().split())
    if not re.fullmatch(r"[\w ]+[.!]?", normalized):
        return False, None
    verb, *phrase = split_words(normalized)
    if verb not in _ACTIONS or not phrase or "e" in phrase:
        return False, None

    if _LIGHTS in state.tools or _STUDIO_TOOL in state.tools:
        selected, route = _main_light_request(state, phrase, _ACTIONS[verb], aliases, split_words)
        if selected:
            return True, route

    noun = tuple(phrase[1:] if phrase[0] == "la" else phrase)
    if not noun:
        return False, None
    primary = {tuple(phrase), noun}
    if noun[0] == "ventola":
        if noun[1:] == ("del", "bagno"):
            primary.add(("ventola", "bagno"))
        elif noun[1:] == ("bagno",):
            primary.add(("ventola", "del", "bagno"))
    secondary = set()
    if noun[0] in {"luce", "lampada"} and len(noun) > 1:
        if noun[1] in {"in", "di", "del", "della", "dello"}:
            return False, None
        secondary.add(noun[1:])

    candidates = []
    conflicts = set()
    for keys in (primary, secondary):
        for name, tool in tools:
            # The aliases still come from HA and configured names. The allowlist
            # supplies no names and confers no exposure by itself.
            eligible = DEVICE_TOOL_TARGETS[name].intersection(tool.field_targets.get("target", ()))
            for label, ids in sorted(tool.name_map.get("target", {}).items()):
                key = tuple(split_words(label))
                if key not in keys:
                    continue
                for target in set(ids).intersection(eligible):
                    candidates.append(NamedDeviceRoute(target, name, label, _ACTIONS[verb]))
        if candidates:
            conflicts.update(target for key in primary | keys for target in aliases.get(key, ()))
            break
    if not candidates:
        return False, None
    routes = {(candidate.target, candidate.tool) for candidate in candidates}
    if len(routes) != 1:
        return True, None
    route = candidates[0]
    tool = state.tools[route.tool]
    domain = route.target.split(".", 1)[0]
    if (not _has_exact_adapter(tool, domain)
            or not _safe_alias(state, route.target, conflicts)):
        return True, None
    return True, route

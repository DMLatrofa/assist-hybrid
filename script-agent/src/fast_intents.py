"""Recognize complete Italian commands for lights and propose a tool call."""

import re
import unicodedata
from collections import defaultdict
from dataclasses import dataclass

from action_validation import (_domains, _signature, area_light_request_allowed, area_light_targets,
                               catalog_aliases, direct_light_request, resolve_mentions,
                               uncertain_command, words)
from named_devices import DEVICE_TOOL_TARGETS, has_named_device_routes, named_device_request
import room_lights
from tool_mapping import required_fields

try:
    from hassil import Intents, recognize_all
except ModuleNotFoundError as error:
    if error.name != "hassil":
        raise
    Intents = None


_VERBS = {"on": "accendi", "off": "spegni"}
_REFERENCES = {"accendila": "on", "accendilo": "on", "spegnila": "off", "spegnilo": "off"}
_TARGET_PHRASES = (
    "{alias}", "la {alias}", "la luce {alias}", "la luce in {alias}", "la luce di {alias}",
    "la lampada {alias}", "la lampada in {alias}", "la lampada di {alias}",
)
_AREA_PHRASES = ("la luce in {alias}", "le luci del {alias}")
_BRIGHTNESS = re.compile(
    r"(?:imposta|regola|metti) la luminosit[àa] (?:in|di|del|dello|della) "
    r"(?P<room>[\w ]+) al (?P<level>100|[1-9]?[0-9])(?: ?%| per cento)[.!]?"
)
_MISHEARD_LIGHT = re.compile(r"(accendi|spegni) alluce (?:di|in) (.+)")
_COMPLETE = re.compile(r"[\w ]+[.!]?")


def _clean(text):
    normalized = " ".join(unicodedata.normalize("NFC", text).casefold().split())
    return normalized.rstrip(".!").rstrip() if _COMPLETE.fullmatch(normalized) else ""


def is_light_reference(text):
    """Whether the whole phrase is an Italian light-command pronoun."""
    return _clean(text) in _REFERENCES


def light_repetition(pending, answer):
    """Only an explicit restatement can replace a suspected STT error."""
    typo = _MISHEARD_LIGHT.fullmatch(_clean(pending or ""))
    if not typo:
        return None
    phrase = f"la luce in {typo[2]}"
    full = f"{typo[1]} {phrase}"
    return full if _clean(answer) in (phrase, full) else None


@dataclass(frozen=True)
class FastMatch:
    text: str
    proposal: tuple[str, dict]
    target: str


@dataclass(frozen=True)
class _Candidate:
    tool: str
    target: str
    args: dict

    def match(self, text):
        args = {field: value.copy() if isinstance(value, list) else value
                for field, value in self.args.items()}
        return FastMatch(text, (self.tool, args), self.target)


def _single_light(state, target):
    if not target.startswith("light."):
        return False
    geometry = state.geometry
    if geometry and (target in getattr(geometry, "group_ids", ())
                     or target in getattr(geometry, "group_members", {})):
        return False
    info = getattr(state, "hass_info", None)
    if info is not None:
        entity = info.entities.get(target)
        return bool(entity and entity.platform != "group")
    return bool(geometry and target in geometry.entity_areas)


def _declared_light_group(entity, target):
    if not entity or entity.entity_id != target or entity.platform != "group":
        return None
    members = entity.attributes.get("entity_id")
    if (not isinstance(members, list) or not all(isinstance(member, str) for member in members)
            or len(members) < 2 or len(set(members)) != len(members)):
        return None
    return set(members)


def _complete_light_group(state, target, *, pinned_members=None):
    info = getattr(state, "hass_info", None)
    if not info or not target.startswith("light."):
        return False
    members = _declared_light_group(info.entities.get(target), target)
    geometry_members = state.geometry.group_members.get(target, ())
    if not members or len(geometry_members) != len(members) or set(geometry_members) != members:
        return False
    catalog_group = info.catalog_entities.get(target)
    if catalog_group and _declared_light_group(catalog_group, target) != members:
        return False
    # A dedicated HA script can pin the complete group. The children are
    # verified from the inventory only, without becoming callable on their own.
    if pinned_members == members and members.isdisjoint(info.entities):
        return bool(catalog_group) and all(
            (child := info.catalog_entities.get(key)) is not None
            and child.entity_id == key and child.domain == "light"
            and child.platform != "group" and key not in state.geometry.group_ids
            and key not in state.geometry.group_members
            for key in members
        )
    for member in members:
        catalog_member = info.catalog_entities.get(member)
        if (not _single_light(state, member) or info.entities[member].entity_id != member
                or (catalog_member and (catalog_member.entity_id != member
                                       or catalog_member.platform == "group"))):
            return False
    return True


class LightFastPath:
    def __init__(self):
        self._snapshot = None
        self._grammar = None
        self._candidates = {}
        self._area_candidates = {}
        self._references = {}
        self._group_routes = {}

    def _refresh(self, state):
        snapshot = (
            id(state.tools), id(state.geometry), id(getattr(state, "hass_info", None)),
            id(getattr(state, "overrides", None)), getattr(state, "configuration_revision", 0),
        )
        if snapshot == self._snapshot:
            return
        aliases = {" ".join(tokens): ids for tokens, ids in catalog_aliases(state).items()}
        candidates = defaultdict(dict)
        area_candidates = defaultdict(list)
        area_routes = defaultdict(set)
        references = defaultdict(lambda: defaultdict(set))
        groups = {target for target in getattr(state.geometry, "group_ids", ())
                  if _complete_light_group(state, target)}
        group_routes = defaultdict(set)
        for name, tool in state.tools.items():
            if name in DEVICE_TOOL_TARGETS:
                continue
            domains = _domains(tool)
            if domains and "light" not in domains:
                continue
            params = (tool.tool.get("function") or {}).get("parameters") or {}
            properties = params.get("properties") or {}
            required = required_fields(tool)
            areas = area_light_targets(state, tool)
            for target in areas:
                area_routes[target].add(name)
            actions = (*_VERBS, "set") if areas and tool.intent_actions.get("set") == {} else _VERBS
            for action in actions:
                signature = _signature(tool, action, {})
                if (signature is None or signature.keys() & tool.name_map.keys()
                        or not signature.keys() <= properties.keys()):
                    continue
                if areas:
                    for label, ids in tool.name_map["stanza"].items():
                        alias = " ".join(words(label))
                        if len(ids) == 1 and ids[0] in areas and aliases.get(alias) == set(ids):
                            args = {**signature, "stanza": label}
                            area_candidates[action, alias].append(_Candidate(name, ids[0], args))
                if action == "set":
                    continue
                for field, mapping in tool.name_map.items():
                    if tool.field_kinds.get(field) != "entity" or not required <= signature.keys() | {field}:
                        continue
                    schema = properties.get(field, {})
                    multiple = schema.get("type") == "array"
                    if (schema.get("items", {}) if multiple else schema).get("type") != "string":
                        continue
                    route = (name, field)
                    selected_groups = groups.intersection(tool.field_targets.get(field, ()))
                    for target in selected_groups:
                        group_routes[action, target].add(route)
                    for label, ids in sorted(mapping.items()):
                        alias = " ".join(words(label))
                        if len(ids) != 1 or aliases.get(alias) != set(ids):
                            continue
                        target = ids[0]
                        if field in tool.field_targets and target not in tool.field_targets[field]:
                            continue
                        single = _single_light(state, target)
                        if not single and target not in selected_groups:
                            continue
                        args = {**signature, field: [label] if multiple else label}
                        candidate = _Candidate(name, target, args)
                        candidates[action, alias].setdefault(route, candidate)
                        if single:
                            references[action, target][route].add(alias)
        self._grammar = Intents.from_dict({
            "language": "it",
            "lists": {"alias": {"values": sorted(aliases)}},
            "intents": {
                action: {"data": [{"sentences": [
                    f"{verb} {phrase}" for phrase in (*_TARGET_PHRASES, *_AREA_PHRASES)
                ]}]}
                for action, verb in _VERBS.items()
            },
        }) if candidates or area_candidates else None
        self._candidates = candidates
        # Retain ambiguous aliases so they can still block a competing entity match.
        self._area_candidates = {
            key: routes[0] if len(routes) == 1 and len(area_routes[routes[0].target]) == 1 else None
            for key, routes in area_candidates.items()
        }
        self._references = references
        self._group_routes = group_routes
        self._snapshot = snapshot

    def recognize(self, state, text, language, last_targets=(), *, bindings_only=False, allow_fan=False):
        """Return at most one proposal for independent validation, or abstain."""
        if Intents is None or (language or "").lower().replace("_", "-").split("-")[0] != "it":
            return None
        brightness = None if bindings_only else _BRIGHTNESS.fullmatch(" ".join(text.casefold().split()))
        if brightness and not uncertain_command(text):
            self._refresh(state)
            room = brightness["room"]
            area = self._area_candidates.get(("set", room))
            if not area or " e " in room or not area_light_request_allowed(state, text, area.target):
                return None
            mentions, _ = resolve_mentions(state, text)
            start = len(words(brightness.string[:brightness.start("room")]))
            if mentions != [(start, start + len(words(room)), {area.target})]:
                return None
            args = {**area.args, "luminosita": int(brightness["level"])}
            return FastMatch(text, (area.tool, args), area.target)
        clean = _clean(text)
        if not clean or " e " in clean or uncertain_command(text):
            return None
        configured, choice = room_lights.match(state, clean)
        if configured:
            return FastMatch(text, choice.proposal, choice.target) if choice else None
        if has_named_device_routes(state):
            named, named_route = named_device_request(state, clean, catalog_aliases(state), words)
            if named:
                if not named_route or (bindings_only and not named_route.target.startswith("light.")
                        and not (allow_fan and named_route.target == "switch.ventola_bagno")):
                    return None
                return FastMatch(text, named_route.proposal, named_route.target)
        if bindings_only:
            return None
        direct, route = direct_light_request(state, clean)
        if direct:
            return FastMatch(text, route.proposal, route.area) if route else None
        action = _REFERENCES.get(clean)
        if not action and clean.split(" ", 1)[0] not in _VERBS.values():
            return None
        if action and len(last_targets) != 1:
            return None
        self._refresh(state)
        if self._grammar is None:
            return None
        if action:
            routes = self._references.get((action, last_targets[0]), {})
            if len(routes) != 1:
                return None
            labels = next(iter(routes.values()))
            # Try only present-day labels which identify this one route and
            # the recorded ID when parsed as an ordinary complete command.
            for alias in sorted(labels, key=lambda value: (len(value), value)):
                effective = f"{_VERBS[action]} {alias}"
                candidate = self._explicit(effective)
                if candidate and candidate.target == last_targets[0]:
                    return candidate.match(effective)
            return None

        candidate = self._explicit(clean, area_state=state)
        if not candidate:
            return None
        return candidate.match(text)

    def clarification(self, state, text, language):
        """Suggest wording for an area. Never use a repaired phrase to act."""
        typo = _MISHEARD_LIGHT.fullmatch(_clean(text))
        if not typo or not getattr(state, "hass_info", None) or uncertain_command(text):
            return None
        phrase = f"la luce in {typo[2]}"
        suggestion = self.recognize(state, f"{typo[1]} {phrase}", language)
        if not suggestion:
            return None
        area = state.geometry.area_of(suggestion.target)
        if area not in state.hass_info.areas:
            return None
        mentions, tokens = resolve_mentions(state, text)
        if mentions != [(3, len(tokens), {area})]:
            return None
        verb = "accendere" if typo[1] == "accendi" else "spegnere"
        return f"Quale luce vuoi {verb}? Puoi dire «{phrase}»."

    def _explicit(self, text, *, area_state=None):
        resolutions = {}
        for match in recognize_all(text, self._grammar):
            action, alias = match.intent.name, match.entities["alias"].value
            key = (action, alias)
            entity_phrase = any(text == f"{_VERBS[action]} {phrase.format(alias=alias)}"
                                for phrase in _TARGET_PHRASES)
            area_phrase = area_state is not None and key in self._area_candidates and any(
                text == f"{_VERBS[action]} {phrase.format(alias=alias)}" for phrase in _AREA_PHRASES
            )
            if entity_phrase or area_phrase:
                resolutions[key] = (entity_phrase, area_phrase)
        if len(resolutions) != 1:
            return None
        (action, alias), (entity_phrase, area_phrase) = resolutions.popitem()
        candidates = self._candidates.get((action, alias), {}) if entity_phrase else {}
        if area_phrase:
            area = self._area_candidates[action, alias]
            if candidates or area is None or not area_light_request_allowed(area_state, text, area.target):
                return None
            mentions, tokens = resolve_mentions(area_state, text)
            if mentions == [(len(tokens) - len(alias.split()), len(tokens), {area.target})]:
                return area
            return None
        if len(candidates) != 1:
            return None
        candidate = next(iter(candidates.values()))
        if len(self._group_routes.get((action, candidate.target), ())) > 1:
            return None
        return candidate

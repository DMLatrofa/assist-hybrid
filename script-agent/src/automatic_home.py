"""Derive a command catalog from HA. Only deliberate exceptions go to disk."""
import asyncio
from collections import Counter, defaultdict
import hashlib
import json
import logging
import os
from pathlib import Path
import time
import re

import home_profile as hp
import script_bindings

FILE = "assist-exceptions.json"
LOG = logging.getLogger(__name__)
# Never treat a generic switch as a lamp. HA can expose a light wrapper instead.
RESERVED = re.compile(r"\b(?:and|e|ed|non|not|never|all|tutto|tutti|tutte|ovunque|everything|"
                      r"accendi|spegni|attiva|disattiva|turn|switch|run|avvia|esegui|set|stop|cancel|annulla)\b")


def words(value):
    name = hp.clean(value) if isinstance(value, str) else ""
    if (re.fullmatch(r"[^\W_][\w '\-]{0,62}", name) and not RESERVED.search(name)
            and name not in ("light", "luce", "lights", "luci", "heating", "riscaldamento",
                             "radiator", "termosifone", "them", "yes", "sì", "no")):
        return name
    return ""


def variations(role, name):
    """Keep the original name and a noun-free form for common spoken requests."""
    name = words(name)
    if name:
        yield name
        nouns = {"lights": "luce|lampada|lampadina|light|lamp",
                 "heat": "termosifone|valvola|riscaldamento|radiator|heating",
                 "humidity": "umidità|humidity", "temperature": "temperatura|temperature"}
        if role in nouns:
            noun = nouns[role]
            bare = re.sub(rf"^(?:{noun}) (?:(?:del|dello|della|in|di|the) )?| (?:{noun})$", "", name)
            if bare != name and words(bare):
                yield bare


def pin(row):
    return hashlib.sha256(json.dumps(hp.identity(row), sort_keys=True).encode()).hexdigest()


def validate(rules):
    if not isinstance(rules, dict) or len(rules) > 512:
        raise ValueError("Invalid exception list.")
    for key, entry in rules.items():
        if (not isinstance(key, str) or not hp.ID.fullmatch(key) or not isinstance(entry, dict)
                or set(entry) != {"pin", "aliases", "exclude", "primary"}
                or not isinstance(entry["pin"], str) or not re.fullmatch("[0-9a-f]{64}", entry["pin"])
                or not isinstance(entry["aliases"], list) or len(entry["aliases"]) > 12
                or any(not words(n) or words(n) != n for n in entry["aliases"])
                or any(type(entry[k]) is not bool for k in ("exclude", "primary"))
                or entry["primary"] and (entry["exclude"] or not key.startswith("light."))):
            raise ValueError("Use simple aliases and select only an available light as the room default.")
    return rules


def fingerprint(info):
    """Ignore telemetry. Include the topology, names and exposure that affect routing."""
    def rows(entities):
        for key, e in sorted(entities.items()):
            attrs = info.states[key].attributes if key in info.states else e.attributes
            members = attrs.get("entity_id")
            modes = attrs.get("supported_color_modes")
            yield (key, key in info.states, tuple(e.names), e.area_id, e.device_id, e.platform,
                   attrs.get("device_class"), attrs.get("supported_features"),
                   tuple(sorted(modes)) if isinstance(modes, (list, tuple, set)) else (),
                   tuple(sorted(members)) if isinstance(members, list) and all(isinstance(m, str) for m in members) else ())
    return (tuple(rows(info.entities)), tuple(rows(info.catalog_entities)),
            tuple((k, tuple(a.names), a.floor_id) for k, a in sorted(info.areas.items())),
            tuple((k, tuple(f.names)) for k, f in sorted(info.floors.items())),
            tuple(sorted(info.device_names.items())))


def build(info, rules, overrides=None):
    """No alias can grant exposure. Suppress conflicting names instead of picking an ID."""
    validate(rules)
    items = hp.catalog(info)
    names = getattr(overrides, "names", None)
    def spoken(kind, key, obj):
        return names.names_for(kind, key, obj.names) if names else obj.names

    children = {m for row in items.values() for m in row["members"]}
    counts = Counter(m for row in items.values() for m in row["members"])
    blocked = {k for k, row in items.items() if any(counts[m] > 1 for m in row["members"])}
    # Nested groups may share hidden descendants. Never expand them by guessing.
    blocked.update(k for k, row in items.items()
                   if any(items.get(m, {}).get("members") for m in row["members"]))
    incomplete = {items[k]["role"] for k in blocked}
    stale = set(rules) - set(items)
    choices = defaultdict(list)
    primary = {}
    aliases = defaultdict(dict)
    for key, row in items.items():
        rule = rules.get(key, {})
        if rule and pin(row) != rule["pin"]:
            stale.add(key)
        if key in children or key in stale or key in blocked or rule.get("exclude"):
            blocked.add(key)
            continue
        role = row["role"]
        entity = info.entities[key]
        for name in (*spoken("entity", key, entity), *rule.get("aliases", [])):
            for label in variations(role, name):
                aliases[key][label] = None
        if row["area"] and role not in ("script", "shopping"):
            scope = (role, row["area"])
            choices[scope].append(key)
            if rule.get("primary"):
                if scope in primary:
                    raise ValueError("Choose only one default lamp per room.")
                primary[scope] = key
    # Prevent a switched group from slipping an excluded member back into a plan.
    excluded = {k for k, rule in rules.items() if rule["exclude"]} | stale
    for key in children:
        if key in rules and not rules[key]["exclude"]:
            stale.add(key)
            excluded.add(key)
    for key, row in items.items():
        if set(row["members"]) & excluded:
            blocked.add(key)
            incomplete.add(row["role"])
    for key in stale:
        incomplete.add(hp.ROLES.get(key.split(".")[0], "sensor"))
    unresolved = []
    for scope, keys in choices.items():
        role, area = scope
        room = info.areas.get(area)
        if not room:
            continue
        labels = [words(x) for x in spoken("area", area, room) if words(x)]
        key = primary.get(scope)
        if not key:
            plausible = [k for k in keys if set(labels).intersection(aliases[k])]
            key = keys[0] if len(keys) == 1 else plausible[0] if len(plausible) == 1 else None
        if role in incomplete or not key or key in blocked:
            for candidate in keys:
                for label in labels:
                    aliases[candidate].pop(label, None)
            unresolved.append((role, room.name))
            continue
        for label in labels:
            if scope in primary:
                for candidate in keys:
                    aliases[candidate].pop(label, None)
            aliases[key][label] = None
    owners = defaultdict(set)
    for key, labels in aliases.items():
        if key not in blocked:
            for label in labels:
                owners[items[key]["role"], label].add(key)
    resolved = []
    for key, row in items.items():
        if key in blocked:
            continue
        role = row["role"]
        labels = [n for n in aliases[key] if all(owners[role, form] == {key}
                                                   for form in variations(role, n))]
        if role == "shopping" and sum(r["role"] == role and k not in blocked for k, r in items.items()) > 1:
            unresolved.append((role, row["label"]))
            continue
        if not labels:
            incomplete.add(role)
            unresolved.append((role, row["label"]))
            continue
        resolved.append(dict(row, names=labels, degrees=None))
    return dict(active=True, automatic=True, items=resolved, degrees=None, conflicts=unresolved,
                incomplete=sorted(incomplete), stale=sorted(stale), collisions=sorted(n for (_, n), ids in owners.items() if len(ids) > 1))


def enabled(path):
    """Support mounted installations without recreating the Docker service."""
    flag = os.getenv("HYBRID_DISCOVERY")
    if flag is not None:
        return flag == "true"
    marker = Path(path).with_name("assist-discovery.enabled")
    return marker.is_file() and not marker.is_symlink() and marker.stat().st_size == 0


def configure(state, path, *, script_only=False):
    """Never broaden an existing manual profile or replace a configured script adapter."""
    path = Path(path)
    manual = path.with_name(hp.FILE)
    state.auto_scripts = False
    state.home_profile = hp.load(manual)
    state.auto_exceptions = {}
    if manual.exists():
        return
    if os.getenv("HYBRID_START_RESTRICTED") == "true":
        state.home_profile = dict(hp.EMPTY, active=True)
        hp.save(manual, state.home_profile)
        return
    if not enabled(path):
        return
    marker = path.with_name("assist-script-routing.json")
    file = path.with_name(FILE)
    scripts = state.overrides.scripts
    legacy = (scripts.enabled or scripts.actions or scripts.disabled or scripts.domains
              or state.overrides.room_lights
              or (getattr(state, "overrides_path", None) and state.overrides_path.exists()
                  and any(t.name.startswith("script_agent_") and t.exposed for t in state.all_tools)))
    if (script_only or marker.exists()
            or (not file.exists() and (legacy or script_bindings.BINDINGS is not script_bindings.DEFAULTS))):
        if not marker.exists():
            hp.write_json(marker, {"scripts": True})
        state.auto_scripts = True
        return
    if file.exists():
        if file.stat().st_size > hp.LIMIT:
            raise ValueError("Exception list is too large.")
        state.auto_exceptions = validate(json.loads(file.read_bytes()))
    state.home_profile = build(state.hass_info, state.auto_exceptions, state.overrides)
    if not file.exists():
        hp.write_json(file, {})


def exception(state, info, body):
    """Apply one exception to a copy. Never accept a catalog submitted by the browser."""
    rules = state.auto_exceptions.copy()
    key = body.get("id")
    if not isinstance(key, str):
        raise ValueError("Choose a device.")
    if body.get("reset") is True and key in rules:
        del rules[key]
    else:
        row = hp.catalog(info).get(key)
        if not row or body.get("pin") != pin(row):
            raise ValueError("Device changed. Check its current settings.")
        aliases = body.get("aliases", [])
        if not isinstance(aliases, list) or not all(isinstance(n, str) for n in aliases):
            raise ValueError("Invalid spoken names.")
        entry = dict(pin=pin(row), aliases=list(dict.fromkeys(hp.clean(n) for n in aliases)),
                     exclude=body.get("exclude", False), primary=body.get("primary", False))
        if entry["primary"] and row["area"] not in info.areas:
            raise ValueError("Set the room in Home Assistant first.")
        if entry["primary"] or entry["exclude"] or aliases:
            rules[key] = entry
        else:
            rules.pop(key, None)
    draft = build(info, rules, state.overrides)
    if key in rules and rules[key]["primary"]:
        room = info.areas[hp.catalog(info)[key]["area"]]
        current = next((r for r in draft["items"] if r["id"] == key), None)
        if not current or not set(current["names"]).intersection(words(n) for n in room.names):
            raise ValueError("This room name is ambiguous or has no usable shortcut.")
    if key in rules and not rules[key]["exclude"]:
        current = next((r for r in draft["items"] if r["id"] == key), None)
        if not current or any(n not in current["names"] for name in rules[key]["aliases"]
                              for n in variations(current["role"], name)):
            raise ValueError("Name or group conflict. Use a unique name or edit the group.")
    return rules, draft


async def refresh(state):
    """Look for catalog changes away from the voice path. Never prune local exceptions."""
    if not (getattr(state, "auto_scripts", False) or getattr(state, "home_profile", {}).get("automatic")):
        return False
    revision = state.configuration_revision
    fresh = await state.hass.get_home_info()
    unchanged = fingerprint(state.hass_info) == fingerprint(fresh)
    if unchanged and not getattr(state, "auto_scripts", False):
        state.discovery_checked = time.monotonic()
        return False
    if not state.reload_lock.acquire(blocking=False):
        return False
    try:
        if state.configuration_revision != revision or state.model_rebuilding.is_set():
            return False
        if getattr(state, "auto_scripts", False):
            import alias_admin
            tools = await state.hass.get_script_tools(fresh, state.overrides.names)
            state.overrides.scripts.configure_actions(tools)
            if state.configuration_revision != revision:
                return False
            if unchanged and tools == state.all_tools:
                state.discovery_checked = time.monotonic()
                return False
            import copy
            await asyncio.to_thread(alias_admin.apply_candidate, state, fresh, tools,
                                    copy.deepcopy(state.overrides), prune=False, persist=False)
            state.discovery_checked = time.monotonic()
        else:
            profile = build(fresh, state.auto_exceptions, state.overrides)
            if not state.configuration_lock.acquire(blocking=False):
                return False
            try:
                if revision != state.configuration_revision:
                    return False
                state.set_home_info(fresh)
                state.home_profile = profile
                state.configuration_revision += 1
                state.discovery_checked = time.monotonic()
            finally:
                state.configuration_lock.release()
        return True
    finally:
        state.reload_lock.release()


async def watch(state):
    while True:
        await asyncio.sleep(90)
        try:
            await refresh(state)
        except Exception:
            state.discovery_failures = getattr(state, "discovery_failures", 0) + 1
            LOG.warning("Could not refresh the Assist catalog. Keeping the last snapshot.")

"""Read-only inventory questions. Use fresh Assist exposure and live states."""
import asyncio
from collections import Counter
import re
from dataclasses import dataclass


@dataclass(frozen=True)
class Item:
    key: str
    area: str
    name: str
    members: tuple
    room_count: int


@dataclass(frozen=True)
class Report:
    text: str
    items: tuple = ()
    unknown: tuple = ()


def warning(unknown, lang):
    return (" I can't verify " if lang == "en" else " Non riesco a verificare ") + _join(unknown, lang == "en") + "."


_QUESTIONS = {
    "it": {
        "lights": r"(?:che|quali) (?:sono le )?luci (?:sono |ho |ci sono )?accese",
        "radiators": r"(?:che|quali) (?:sono i )?(?:termosifoni|radiatori|caloriferi) (?:sono |ho )?accesi",
        "heating": r"(?:che|quali) (?:termosifoni|radiatori|caloriferi) (?:stanno scaldando|scaldano)",
    },
    "en": {
        "lights": r"(?:what|which) lights are (?:turned |switched )?on",
        "radiators": r"(?:what|which) radiators are (?:turned |switched )?on",
        "heating": r"(?:what|which) radiators are (?:currently )?heating",
    },
}


def question(text, lang):
    text = re.sub(r"[?!.]+$", "", text.casefold())
    if lang == "it":
        text = re.sub(r"^(?:mi dici|dimmi|puoi dirmi|sai dirmi|vorrei sapere) ", "", text)
        text = re.sub(r",? (?:adesso|ora|in casa|per favore|in questo momento)$", "", text)
    elif lang == "en":
        text = re.sub(r"^(?:tell me|can you tell me) ", "", text)
        text = re.sub(r" (?:right now|at home|please)$", "", text)
    return next((kind for kind, pattern in _QUESTIONS.get(lang, {}).items()
                 if re.fullmatch(pattern, text)), None)


def _label(value):
    return " ".join(value.split())[:72] if isinstance(value, str) else ""


def _join(labels, en):
    labels = sorted(labels, key=str.casefold)
    if len(labels) < 2:
        return "".join(labels)
    return ", ".join(labels[:-1]) + (" and " if en else " e ") + labels[-1]


def _radiator(entity, attrs):
    # Exclude cooling systems and central thermostats outside a room.
    modes = attrs.get("hvac_modes") or entity.attributes.get("hvac_modes") or []
    return bool(entity.area_id and isinstance(modes, list) and "heat" in modes
                and all(mode in ("heat", "off", "auto") for mode in modes))


def summarize(info, exposed, states, kind, lang, led):
    en = lang == "en"
    lights = kind == "lights"
    rows = {row["entity_id"]: row for row in states
            if isinstance(row, dict) and isinstance(row.get("entity_id"), str)}
    devices = {}
    children = set()
    for key, entity in info.entities.items():
        grant = exposed.get(key)
        if not isinstance(grant, dict) or grant.get("conversation") is not True:
            continue
        if key != entity.entity_id:
            continue
        row = rows.get(key, {})
        attrs = row.get("attributes") or {}
        if not isinstance(attrs, dict):
            attrs = {}
        if lights:
            if entity.domain != "light" and key != led:
                continue
            members = attrs.get("entity_id", entity.attributes.get("entity_id"))
            if isinstance(members, list):
                children.update(m for m in members if isinstance(m, str) and m != key)
        elif entity.domain != "climate" or not _radiator(entity, attrs):
            continue
        name = _label(attrs.get("friendly_name")) or _label(entity.name)
        area = _label(getattr(info.areas.get(entity.area_id), "name", ""))
        devices[key] = (name, area, row.get("state"), attrs.get("hvac_action"))
    for member in children:
        devices.pop(member, None)
    if not devices:
        return Report("No matching devices are available to Assist." if en else
                "Non trovo dispositivi di questo tipo esposti ad Assist.")
    areas = Counter(area for _, area, _, _ in devices.values())
    active, idle, enabled, unknown = [], [], [], []
    listed = []
    counts = Counter(info.entities[key].area_id for key in devices)
    for key, (name, area, mode, action) in devices.items():
        if area and areas[area] == 1 and (not lights or len(name) <= 3):
            name = area if not lights else ("Light in " if en else "Luce ") + area
        name = name or area or ("Unnamed device" if en else "Dispositivo senza nome")
        if (lights and mode == "on" or not lights and mode in ("heat", "auto")
                and (kind == "radiators" or action == "heating")):
            entity = info.entities[key]
            attrs = rows[key].get("attributes")
            members = (attrs if isinstance(attrs, dict) else {}).get("entity_id", entity.attributes.get("entity_id"))
            if isinstance(members, list) and not all(isinstance(m, str) for m in members):
                raise ValueError("Invalid group membership")
            group = tuple(sorted(members)) if isinstance(members, list) else ()
            listed.append(Item(key, entity.area_id, name, group, counts[entity.area_id]))
        if lights:
            if mode == "on":
                active.append(name)
            elif mode != "off":
                unknown.append(name)
        elif mode == "off" and action != "heating":
            continue
        elif mode not in ("heat", "auto"):
            unknown.append(name)
        elif action == "heating":
            active.append(name)
        elif action in ("idle", "off"):
            idle.append(name)
        elif kind == "radiators":
            enabled.append(name)
        else:
            unknown.append(name)
    parts = []
    if active:
        if lights:
            if en:
                parts.append(_join(active, en) + (" is on" if len(active) == 1 else " are on"))
            else:
                parts.append(("È accesa " if len(active) == 1 else "Sono accese ") + _join(active, en))
        else:
            parts.append(("Radiators are heating in " if en else "Riscaldamento in corso in ") + _join(active, en))
    elif not unknown:
        if lights:
            parts.append("All lights are off" if en else "Tutte le luci sono spente")
        elif not idle and not enabled:
            parts.append("All radiators are off" if en else "Tutti i termosifoni sono spenti")
        elif kind == "heating":
            parts.append("No radiators are heating" if en else "Nessun termosifone sta scaldando")
    if idle and kind == "radiators":
        parts.append(("Enabled but idle in " if en else "Accesi ma in attesa in ") + _join(idle, en))
    if enabled:
        parts.append(("Enabled in " if en else "Accesi in ") + _join(enabled, en)
                     + (". Heating activity is unknown" if en else ". Non so se stiano scaldando"))
    if unknown:
        if not active and not idle and not enabled:
            parts.append(("No confirmed lights on" if lights else "No radiators confirmed on") if en else
                         ("Nessuna luce risulta accesa" if lights else "Nessun termosifone risulta acceso"))
        parts.append(("I can't verify " if en else "Non riesco a verificare ") + _join(unknown, en))
    return Report(". ".join(parts) + ".", tuple(listed), tuple(unknown))


async def read_status(state, kind, lang, led):
    async with asyncio.timeout(4):
        access, states = await asyncio.gather(
            state.hass._registry_command({"type": "homeassistant/expose_entity/list"}),
            state.hass._registry_command({"type": "get_states"}))
    exposed = access.get("exposed_entities") if isinstance(access, dict) else None
    if not isinstance(exposed, dict) or not isinstance(states, list):
        raise ValueError("Invalid Home Assistant response")
    return summarize(state.hass_info, exposed, states, kind, lang, led)

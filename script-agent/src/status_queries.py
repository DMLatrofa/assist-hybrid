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


_ITALIAN_RADIATORS = r"(?:termosifoni|radiatori|caloriferi)"
_ENGLISH_ON = r"(?:(?:still|currently) )?(?:(?:turned|switched) )?on"
_QUESTIONS = {
    "it": {
        "lights": r"(?:che|quali) (?:sono le )?luci (?:sono |ho |ci sono )?(?:ancora )?accese",
        "radiators": (
            rf"(?:che|quali) (?:sono i )?{_ITALIAN_RADIATORS} (?:sono |ho )?(?:ancora )?accesi|"
            r"in quali stanze (?:[eè] (?:ancora )?acceso il riscaldamento|"
            r"il riscaldamento [eè] (?:ancora )?acceso)"
        ),
        "heating": rf"(?:che|quali) {_ITALIAN_RADIATORS} (?:stanno (?:ancora )?scaldando|scaldano)",
    },
    "en": {
        "lights": rf"(?:what|which) lights are {_ENGLISH_ON}",
        "radiators": (rf"(?:what|which) (?:radiators are {_ENGLISH_ON}|"
                      rf"rooms have (?:the )?heating {_ENGLISH_ON})"),
        "heating": r"(?:what|which) radiators are (?:(?:currently|still) )?heating",
    },
}
_READ_PREFIX = {
    "it": re.compile(
        r"^(?:per favore,? )?(?:(?:mi (?:dici|sai dire|controlli)|dimmi|controlla|verifica|"
        r"(?:puoi|potresti) (?:dirmi|controllare|verificare)|"
        r"(?:sai|sapresti) dirmi|vorrei sapere),? (?:per favore,? )?)?"
    ),
    "en": re.compile(
        r"^(?:please,? )?(?:(?:(?:can|could|would) you (?:please )?)?(?:tell me|show me|check),? |"
        r"i(?:'d| would) like to know )?"
    ),
}
_READ_SUFFIX = {
    "it": re.compile(r"(?:,? (?:adesso|ora|in casa|in questo momento))?(?:,? per favore)?$"),
    "en": re.compile(r"(?:,? (?:now|right now|at home))?(?:,? please)?$"),
}


def read_question_body(text, lang):
    """Strip courtesy and timing phrases from complete read questions."""
    text = " ".join(text.casefold().replace("’", "'").split()).rstrip("?!.").rstrip()
    if lang in _READ_PREFIX:
        text = _READ_PREFIX[lang].sub("", text)
        text = _READ_SUFFIX[lang].sub("", text)
    return text


def question(text, lang):
    text = read_question_body(text, lang)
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

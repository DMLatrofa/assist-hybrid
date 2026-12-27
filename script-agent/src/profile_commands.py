"""Deterministic bilingual planning for direct Assist controls."""
from dataclasses import dataclass
import re

import inventory_commands as inventory
import status_queries
from home_profile import catalog, clean, identity
from studio_palette import PALETTE, ALIASES


@dataclass(frozen=True)
class Action:
    row: dict
    verb: str
    options: dict
    start: bool = False


class Unclear(ValueError):
    pass


def one(rows, role, name):
    matches = [r for r in rows if r["role"] == role and name in r["names"]]
    if len(matches) != 1:
        raise Unclear
    return matches[0]


def noun_forms(value):
    """Keep the original phrase and each step of stripping its preposition and article."""
    rest = re.sub(r"^(?:in|nel|nello|nella|di|del|dello|della|al|alla) ", "", value)
    return value, rest, re.sub(r"^(?:the|la|il|lo|i|le) ", "", rest)


def noun(value):
    return noun_forms(value)[-1]


def lighting(rows, value, verb):
    value = noun(re.sub(r"^(?:luce|lampada|light) ", "", value))
    value = re.sub(r" light(?=$| (?:to |at )?\d{1,3}\s*(?:%|percent)$)", "", value)
    choices = []
    for row in rows:
        if row["role"] != "lights":
            continue
        for name in row["names"]:
            if value != name and not value.startswith(name + " "):
                continue
            tail = value[len(name):].strip()
            options = {}
            pct = re.search(r"(?:^| )(?:(?:al|a|to|at) )?(\d{1,3})\s*(?:%|percent|per cento)$", tail)
            if pct and 1 <= int(pct[1]) <= 100:
                options["brightness_pct"] = int(pct[1])
                tail = tail[:pct.start()].strip()
            if tail:
                tone = {"red": "rosso", "blue": "blu", "green": "verde", "yellow": "giallo",
                        "purple": "viola", "pink": "rosa", "orange": "arancione", **ALIASES}.get(tail, tail)
                if tone in PALETTE:
                    options["hs_color"] = PALETTE[tone]
                elif tone in ("white", "warm white", "bianca", "bianco", "bianca calda", "cool white", "bianca fredda"):
                    options["color_temp_kelvin"] = 6000 if tone in ("cool white", "bianca fredda") else 2700
                else:
                    continue
            if (verb == "off" and options) or (verb == "set" and not options):
                continue
            choices.append(Action(row, "off" if verb == "off" else "on", options))
    if len(choices) != 1:
        raise Unclear
    return choices[0]


def missing_room(text, lang):
    text = clean(text)
    pattern = (r"(?:turn|switch) (?:on|off) (?:the )?(light|radiator)" if lang == "en" else
               r"(?:accendi|spegni) (?:(?:la|il) )?(luce|termosifone)")
    match = re.fullmatch(pattern, text)
    if match:
        return ("lights" if match[1] in ("light", "luce") else "heat"), text


def clause(rows, text, lang):
    script = re.fullmatch(r"(?:run|start|avvia|esegui) (.+)", text)
    if script:
        return Action(one(rows, "script", script[1]), "run", {})
    command = re.fullmatch(r"(?:(accendi|attiva|spegni|disattiva|imposta|metti|turn on|turn off|switch on|switch off|set) )?(.+)", text)
    if not command:
        raise Unclear
    word, value = command.groups()
    verb = ("on" if word in ("turn on", "switch on", "accendi", "attiva") else
            "off" if word in ("turn off", "switch off", "spegni", "disattiva") else "set")
    value = noun(value)
    # A spoken alias may include a device noun. Refuse conflicting short and long forms.
    literal = [row for row in rows if row["role"] == "lights" and value in row["names"]]
    heat = re.fullmatch(r"(?:riscaldamento|termosifon[ei]|radiator[ei]?|radiators|heating|temperatura|temperature) (.+)", value)
    setting = re.fullmatch(r"(.+?) (?:a|to|at) (\d{1,2}(?:[.,]\d)?)\s*(?:gradi|°c?|degrees)?", value)
    if setting and verb != "off" and (heat or re.search(r"(?:gradi|°c?|degrees)$", value)):
        if literal:
            raise Unclear
        dest = re.sub(r"^(?:riscaldamento|termosifone|radiator|heating|temperatura|temperature) ", "", setting[1])
        return Action(one(rows, "heat", noun(dest)), "on", {"temperature": float(setting[2].replace(",", "."))}, verb == "on")
    if heat and not literal and verb != "set":
        return Action(one(rows, "heat", noun(heat[1])), verb, {})
    if heat or not word and not value.startswith(("luce ", "light ", "lampada ")):
        raise Unclear
    try:
        parsed = lighting(rows, value, verb)
    except Unclear:
        if len(literal) != 1 or verb == "set":
            raise
        return Action(literal[0], verb, {})
    if literal and parsed.row != literal[0]:
        raise Unclear
    return parsed


def resolve(rows, text, lang, listed=None):
    if re.search(r"\b(?:non|no|mai|not|never|don't|except|tranne|senza|unless)\b", text):
        raise Unclear
    parts = re.split(r",? (?:e|ed|and) (?=(?:spegni|accendi|attiva|disattiva|metti|imposta|avvia|esegui|turn|switch|set|run|start) )", text)
    if len(parts) > 1:
        if len(parts) > 8:
            raise Unclear
        actions = [clause(rows, part, lang) for part in parts]
    else:
        request = inventory.parse(text, lang, max_rooms=len(rows))
        if request:
            role = request.kind
            pool = rows
            if role == "follow":
                if not listed or request.reference and request.reference != listed.kind:
                    raise Unclear
                role = listed.kind
                pool = [r for r in rows if r["id"] in listed.items]
            if role not in ("lights", "heat", "both"):
                raise Unclear
            selection = ([one(pool, role, name) for name in request.rooms] if request.rooms else
                         [r for r in pool if r["role"] in (("lights", "heat") if role == "both" else (role,))])
            actions = [Action(r, request.action, {}) for r in selection]
        else:
            shared = re.fullmatch(r"(accendi|spegni|turn on|turn off) (.+)", text)
            if shared and re.search(r" (?:e|and) ", shared[2]):
                actions = [clause(rows, shared[1] + " " + name, lang)
                           for name in re.split(r" (?:e|and) ", shared[2])]
            else:
                actions = [clause(rows, text, lang)]
    if not actions or len(set(a.row["id"] for a in actions)) != len(actions):
        raise Unclear
    return actions


def radiator_question(rows, text):
    """Offer one named room only. A later yes must resolve the same configured entity."""
    from italian_dictionary import heating_hint
    hint = heating_hint(text)
    if not hint:
        return None
    room = hint.split(" ", 2)[2]
    try:
        row = one(rows, "heat", room)
        actions = resolve(rows, hint, "it")
    except Unclear:
        return None
    if actions == [Action(row, "off", {})]:
        return text, hint, row["id"], room
    return None


def checked(row, info, available):
    key = row["id"]
    if key not in available or identity(available[key]) != identity(row):
        raise Unclear
    state = info.states[key]
    if state.state in (None, "unknown", "unavailable", ""):
        raise Unclear
    return state


def service(action, state, default):
    row, verb, data = action.row, action.verb, dict(action.options)
    attrs = state.attributes
    if row["role"] == "script" and verb == "run":
        return "script", "turn_on", {}
    if row["role"] == "shopping":
        return "todo", {"add": "add_item", "complete": "update_item"}[verb], data
    if row["role"] == "lights" and state.state in ("on", "off"):
        modes = set(attrs.get("supported_color_modes", []))
        if ("brightness_pct" in data and not modes.difference({"onoff", "unknown"}) or
                "hs_color" in data and not modes.intersection({"hs", "xy", "rgb", "rgbw", "rgbww"}) or
                "color_temp_kelvin" in data and ("color_temp" not in modes or not
                    attrs.get("min_color_temp_kelvin", 0) <= data["color_temp_kelvin"] <= attrs.get("max_color_temp_kelvin", 10000))):
            raise Unclear
        return "light", "turn_" + verb, data
    if row["role"] != "heat" or state.state not in ("heat", "off"):
        raise Unclear
    if not {"heat", "off"}.issubset(attrs.get("hvac_modes", [])):
        raise Unclear
    if verb == "off":
        return "climate", "set_hvac_mode", {"hvac_mode": "off"}
    temp = data.get("temperature")
    if temp is None and state.state == "off":
        temp = row["degrees"] if row["degrees"] is not None else default
    if temp is None:
        return "climate", "set_hvac_mode", {"hvac_mode": "heat"}
    if (attrs.get("temperature_unit", "°C") != "°C" or not 5 <= temp <= 35
            or not attrs.get("min_temp", 5) <= temp <= attrs.get("max_temp", 35)
            or not attrs.get("supported_features", 0) & 1):
        raise Unclear
    return "climate", "set_temperature", {"temperature": temp, "hvac_mode": "heat"}


def sensor(rows, text):
    for role, pattern in (
        ("temperature", r"(?:quanti gradi (?:ci sono|fa)|che temperatura (?:c'è|fa)|temperatura|what(?:'s| is) the temperature|temperature) (.+)"),
        ("humidity", r"(?:qual è l'umidità|umidità|what(?:'s| is) the humidity|humidity) (.+)"),
    ):
        match = re.fullmatch(pattern, text)
        if match:
            return one(rows, role, noun(match[1]))


def label(action, params, en):
    verb = action.verb if en else {"on": "accendi", "off": "spegni", "run": "avvia",
                                   "add": "aggiungi", "complete": "completa"}[action.verb]
    if en and verb in ("on", "off"):
        verb = "turn " + verb
    role = action.row["role"]
    prefix = {"heat": "heating" if en else "riscaldamento", "lights": "light" if en else "luce"}.get(role, "")
    details = (f" {params['temperature']:g} °C" if "temperature" in params else "")
    if "brightness_pct" in params:
        details += f" {params['brightness_pct']}%"
    if "hs_color" in params:
        tone = next((name for name, hs in PALETTE.items() if hs == params["hs_color"]), "")
        if en:
            tone = dict(zip(PALETTE, ("red", "orange", "yellow", "lime", "green", "turquoise",
                                     "cyan", "sky blue", "blue", "indigo", "purple", "lilac", "magenta", "pink")))[tone]
        details += " " + tone
    if "color_temp_kelvin" in params:
        details += f" {params['color_temp_kelvin']} K"
    return " ".join(filter(None, (verb, prefix, action.row["names"][0]))) + details


async def run(coordinator, profile, text, lang, snapshot, dry_run, flight=None, session=None, listing=None):
    from conversation import Plan
    from home_extras import _pending_items
    state = coordinator.state
    en = lang == "en"
    rows = profile["items"]
    text = clean(text)
    scope = (snapshot, dry_run, "profile")
    if listing and (listing.scope != scope or listing.lang != lang or listing.expires <= coordinator.store.clock()):
        listing = None
    results = []
    ids = ()
    def reply(message, kind="reply", **kwargs):
        return Plan(kind, message, source="profile", **kwargs)

    try:
        info = await state.hass.get_home_info()
        if profile.get("automatic"):
            import automatic_home
            # The spoken command belongs to its original snapshot. A registry edit
            # must never silently change its meaning during a running turn.
            if automatic_home.fingerprint(info) != automatic_home.fingerprint(state.hass_info):
                raise Unclear
        available = catalog(info)
        query = status_queries.question(text, lang)
        if query:
            role = "lights" if query == "lights" else "heat"
            if role in profile.get("incomplete", ()):
                raise Unclear
            found = []
            for row in rows:
                if row["role"] != role:
                    continue
                live = checked(row, info, available)
                if query == "heating":
                    if not live.attributes.get("hvac_action"):
                        raise Unclear
                    on = live.attributes["hvac_action"] == "heating"
                else:
                    if live.state not in ("on", "off", "heat"):
                        raise Unclear
                    on = live.state != "off"
                if on:
                    found.append(row)
            if not any(row["role"] == role for row in rows):
                raise Unclear
            if not found:
                return reply("None are on." if en else "Nessuno attivo.")
            ids = tuple(r["id"] for r in found)
            plan = reply(", ".join(r["names"][0] for r in found) + ".", targets=ids)
            if session and not dry_run and coordinator._current(snapshot):
                session.listing = inventory.Listing(scope, coordinator.store.clock() + 60, lang, role, ids)
                plan._listen_for_followup = True
            return plan
        reading = sensor(rows, text)
        if reading:
            live = checked(reading, info, available)
            unit = live.attributes.get("unit_of_measurement")
            if unit not in (("°C", "°F") if reading["role"] == "temperature" else ("%",)):
                raise Unclear
            return reply(f"{reading['names'][0]}: {float(live.state):g} {unit}.")
        item = re.fullmatch(r"(aggiungi|completa|add|complete) (.{1,100}?) (?:alla lista della spesa|dalla lista della spesa|to the shopping list|on the shopping list)", text)
        if item or text in ("lista della spesa", "leggi la lista della spesa", "what's on the shopping list", "read the shopping list"):
            todo = next((r for r in rows if r["role"] == "shopping"), None)
            if not todo or re.search(r"\b(?:e|and|non|not)\b", text):
                raise Unclear
            checked(todo, info, available)
            if item and item[1] in ("aggiungi", "add"):
                actions = [Action(todo, "add", {"item": item[2]})]
            else:
                pending = await _pending_items(state.hass, todo["id"])
                if not item:
                    return reply(", ".join(pending.values())[:600] or ("Empty list." if en else "Lista vuota."))
                matches = [uid for uid, name in pending.items() if clean(name) == item[2]]
                if len(matches) != 1:
                    raise Unclear
                actions = [Action(todo, "complete", {"item": matches[0], "status": "completed"})]
        else:
            actions = resolve(rows, text, lang, listing)
            if profile.get("incomplete"):
                bulk = inventory.parse(text, lang, max_rooms=len(rows))
                if bulk and not bulk.rooms and (bulk.kind == "both" or bulk.kind in profile["incomplete"]):
                    raise Unclear
        calls = [service(a, checked(a.row, info, available), profile["degrees"]) for a in actions]
        if profile.get("automatic"):
            for action, (_, name, params) in zip(actions, calls):
                if (name == "set_temperature" and info.states[action.row["id"]].state == "off"
                        and not action.start):
                    # Changing a setpoint alone must never explicitly start heating.
                    params.pop("hvac_mode", None)
        ids = tuple(a.row["id"] for a in actions)
        summary = ", ".join(label(a, c[2], en) for a, c in zip(actions, calls))
        if dry_run:
            plan = reply(summary, "action", targets=ids)
            plan.preview = [dict(target=k, service=f"{d}.{s}", data=p) for k, (d, s, p) in zip(ids, calls)]
            return plan
        if flight is None or not state.configuration_lock.acquire(blocking=False):
            raise Unclear
        try:
            def current():
                return not flight.abandoned and coordinator._current(snapshot)
            for key, (domain, name, params) in zip(ids, calls):
                if not current():
                    raise RuntimeError
                flight.dispatched = True
                await state.hass.call_service(domain, name, service_data=params, target={"entity_id": key},
                                              timeout=8, can_send=current)
                results.append({"script": key, "status": "accepted"})
        finally:
            state.configuration_lock.release()
        if len(actions) == 1 and actions[0].row["role"] == "lights" and not actions[0].options:
            return reply("Got it." if en else "Ricevuto.", "action", targets=ids, results=results)
        return reply(("Accepted: " if en else "Accettato: ") + summary, "action", targets=ids, results=results)
    except Unclear:
        return reply("Check the device name or availability." if en else
                     "Verifica il nome o la disponibilità del dispositivo.", "clarify", issues=["profile-unresolved"])
    except Exception:
        if flight and flight.dispatched and len(results) < len(ids):
            results.append({"script": ids[len(results)], "status": "unknown"})
        count = sum(r["status"] == "accepted" for r in results)
        return reply((f"Accepted {count}. Unable to verify the rest." if en else
                      f"Comandi accettati: {count}. Non posso verificare gli altri."), "error",
                     results=results, issues=["profile-error"])

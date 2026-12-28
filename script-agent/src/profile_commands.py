"""Deterministic bilingual planning for direct Assist controls."""
from dataclasses import dataclass
import re

from action_validation import uncertain_command
import inventory_commands as inventory
from request_phrasing import light_heat_pair, normalize_request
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


def matching(rows, role, names):
    return [row for row in rows if row["role"] == role and names.intersection(row["names"])]


def one(rows, role, name):
    matches = matching(rows, role, {name})
    if len(matches) != 1:
        raise Unclear
    return matches[0]


def noun_forms(value):
    """Keep the original phrase and each step of stripping its preposition and article."""
    rest = re.sub(r"^(?:(?:in|on|at|nel|nello|nella|nei|negli|nelle|di|del|dello|della|dei|degli|delle|al|alla) "
                  r"|(?:nell|dell|all)')", "", value)
    return value, rest, re.sub(r"^(?:(?:the|la|il|lo|i|le|gli) |l')", "", rest)


def noun(value):
    return noun_forms(value)[-1]


LIGHT = r"luce|luci|lampad[ae]|lampadin[ae]|lights?|lamps?"
HEAT = r"riscaldamento|termo[ -]?sifon[ei]|radiator[esi]?|heating|termostat[oi]|thermostats?|calorifer[ei]|valvol[ae]"
ON = ("turn on", "switch on", "accendi", "attiva")
OFF = ("turn off", "switch off", "spegni", "disattiva")
SET = ("set", "imposta", "metti")
COMMAND = re.compile(r"(" + "|".join((*ON, *OFF, *SET)) + r") (.+)")
LOCATIVE = r"(?:(?:in|on|at|nel|nello|nella|nei|negli|nelle) |nell')"

TONE_NAMES = {"red": "rosso", "blue": "blu", "green": "verde", "yellow": "giallo",
              "purple": "viola", "pink": "rosa", "orange": "arancione", **ALIASES}
WHITES = {name: 2700 for name in ("white", "warm white", "bianco", "bianca", "bianco caldo", "bianca calda")}
WHITES.update({name: 6000 for name in ("cool white", "bianco freddo", "bianca fredda")})
TONE = "|".join(sorted(PALETTE.keys() | TONE_NAMES.keys() | WHITES.keys(), key=lambda name: (-len(name), name)))
BRIGHTNESS = re.compile(r"(?:^| )(?:(?:al|a|to|at) |all')?"
                        r"(?:(?P<number>\d{1,3}|one|uno)\s*(?:%|percent|per cento)|massimo|full brightness)$")
TEMPERATURE = re.compile(r"(.+?) (?:a|to|at) (\d{1,2}(?:[.,]\d)?)"
                         r"(?P<half> and a half)?\s*(?P<unit>gradi|°c?|degrees)?(?P<mezzo> e mezzo)?")


def device_forms(value, words):
    """Extract a device noun before or after its complete configured name."""
    names = set()
    for form in noun_forms(value):
        front = re.fullmatch(rf"(?:{words}) (.+)", form)
        back = re.fullmatch(rf"(.+) (?:{words})", form)
        for match in (front, back):
            if match:
                names.update(noun_forms(match[1]))
    return names


def light_setting(value):
    """Yield the full target and its optional brightness and color."""
    options = {}
    pct = BRIGHTNESS.search(value)
    if pct:
        number = pct["number"]
        brightness = 100 if number is None else 1 if number in ("one", "uno") else int(number)
        if not 1 <= brightness <= 100:
            return
    yield value, {}
    if pct:
        options["brightness_pct"] = brightness
        value = value[:pct.start()]
        yield value, options
    tone = re.search(rf"(?:^| )(?:(?:to|su|a) )?({TONE})$", value)
    if tone:
        yield value[:tone.start()], {**options, **light_tone(tone[1])}
    front = re.fullmatch(rf"({LIGHT}) ({TONE}) ({LOCATIVE}.+)", noun(value))
    if front:
        yield f"{front[1]} {front[3]}", {**options, **light_tone(front[2])}


def light_tone(tone):
    if tone in WHITES:
        return {"color_temp_kelvin": WHITES[tone]}
    return {"hs_color": PALETTE[TONE_NAMES.get(tone, tone)]}


def lighting(rows, value, verb, shared_room=""):
    if verb == "off":
        settings = [] if BRIGHTNESS.search(value) else [(value, {})]
    else:
        settings = light_setting(value)
    for target, options in settings:
        if not options and verb == "set":
            continue
        names = set(noun_forms(target)) | device_forms(target, LIGHT)
        if options and shared_room and re.fullmatch(LIGHT, noun(target)):
            names.update(noun_forms(shared_room))
        for row in matching(rows, "lights", names):
            yield Action(row, "off" if verb == "off" else "on", options)


def missing_room(text, lang):
    text = normalize_request(text, lang)
    if uncertain_command(text):
        return None
    text = clean(text)
    pattern = (r"(?:turn|switch) (?:on|off) (?:the )?(light|radiator)" if lang == "en" else
               r"(?:accendi|spegni) (?:(?:la|il) )?(luce|termosifone)")
    match = re.fullmatch(pattern, text)
    if match:
        return ("lights" if match[1] in ("light", "luce") else "heat"), text


def clause(rows, text, *, word="", default_role="lights", shared_room=""):
    script = re.fullmatch(r"(?:run|start|avvia|esegui) (.+)", text)
    if script:
        return Action(one(rows, "script", script[1]), "run", {})
    command = COMMAND.fullmatch(text)
    if command:
        word, value = command.groups()
    else:
        value = text
    verb = "on" if word in ON else "off" if word in OFF else "set"
    literal = set(noun_forms(value))
    setting = TEMPERATURE.fullmatch(value)
    if setting and word and verb != "off":
        dest, number = setting[1], setting[2]
        forms = device_forms(dest, HEAT + r"|temperature|temperatura")
        if forms or setting["unit"]:
            half = bool(setting["half"] or setting["mezzo"])
            if (half and (not setting["unit"] or not number.isdecimal())
                    or setting["half"] and setting["mezzo"]
                    or device_forms(dest, LIGHT) or matching(rows, "lights", literal)):
                raise Unclear
            names = set(noun_forms(dest)) | forms
            matches = matching(rows, "heat", names)
            if len(matches) != 1:
                raise Unclear
            temperature = float(number.replace(",", ".")) + (0.5 if half else 0)
            return Action(matches[0], "on", {"temperature": temperature}, verb == "on")
    heat = device_forms(value, HEAT)
    if heat or default_role == "heat" and not device_forms(value, LIGHT):
        matches = matching(rows, "heat", literal | heat)
        if (verb == "set" or len(matches) != 1
                or heat and matching(rows, "lights", literal | device_forms(value, LIGHT))):
            raise Unclear
        return Action(matches[0], verb, {})
    if not word and not device_forms(value, LIGHT) and not re.search(rf"(?:^| )(?:{LIGHT})(?: |$)", value):
        raise Unclear
    choices = []
    for action in lighting(rows, value, verb, shared_room):
        if action not in choices:
            choices.append(action)
    if len(choices) != 1:
        raise Unclear
    return choices[0]


JOIN = re.compile(r"[,;] (?:(?:e|ed|and) )?(?:(?:poi|quindi|infine|then|finally) )?"
                  r"| (?:e|ed|and) (?!mezzo\b|a half\b)(?:(?:poi|quindi|infine|then|finally) )?"
                  r"| (?:poi|quindi|infine|then|finally) ")
UNSAFE = re.compile(r"\b(?:no|except|tranne|or|o|oppure|perhaps|magari|anzi|but|ma|"
                    r"when|whenever|once|before|after|until|quando|dopo|prima che|a meno che)\b")
READ_CLAUSE = re.compile(r"(?:check|read|tell me|show me|dimmi|controlla|leggi|verifica|che|quali|quanti)\b")


def direct_clause(text, lang):
    text = re.sub(r"^(?:prima|first) | (?:prima|first)$", "", text)
    if lang == "it":
        text = re.sub(r"^(accendi|spegni|attiva|disattiva) prima ", r"\1 ", text)
        text = re.sub(rf"^({LOCATIVE}.+?) voglio ((?:la )?(?:{LIGHT})) (.+)$", r"imposta \2 \1 \3", text)
        text = re.sub(r"^(?:abbassa|alza) (?=(?:la )?(?:luce|lampada) )", "imposta ", text)
        setting = re.fullmatch(r"porta (.+)", text)
        if setting and TEMPERATURE.fullmatch(setting[1]):
            text = "imposta " + setting[1]
    text = clean(normalize_request(text, lang))
    if lang == "en" and text.startswith("dim "):
        pct = BRIGHTNESS.search(text)
        if (not pct or not pct["number"] or not re.search(rf"\b(?:{LIGHT})\b", text)
                or re.search(rf"\b(?:{TONE})\b", text[:pct.start()])):
            raise Unclear
        text = "set " + text[4:]
    return text


def compound(rows, parts):
    if len(parts) > 8:
        raise Unclear
    shared_room = ""
    if len(parts) == 2:
        light, heat = map(COMMAND.fullmatch, parts)
        if (light and light[1] in SET and heat and heat[1] in (*ON, *OFF)
                and any(options and re.fullmatch(LIGHT, noun(target)) for target, options in light_setting(light[2]))):
            room = re.fullmatch(rf"(?:{HEAT}) ({LOCATIVE}.+)", noun(heat[2]))
            if room:
                shared_room = room[1]
    actions = []
    word, default_role = "", "lights"
    for index, part in enumerate(parts):
        command = COMMAND.fullmatch(part)
        if command:
            word = command[1]
            action = clause(rows, part, shared_room=shared_room if index == 0 else "")
            default_role = action.row["role"]
            if action.options:
                word = ""
        elif re.fullmatch(r"(?:run|start|avvia|esegui) .+", part):
            word = ""
            action = clause(rows, part)
        elif word in (*ON, *OFF) and not READ_CLAUSE.match(part):
            action = clause(rows, part, word=word, default_role=default_role)
            if action.options or action.row["role"] != default_role:
                raise Unclear
        else:
            raise Unclear
        actions.append(action)
    if shared_room and (not actions[0].row["area"] or actions[0].row["area"] != actions[1].row["area"]):
        raise Unclear
    return actions


def resolve(rows, text, lang, listed=None, *, incomplete=()):
    text = normalize_request(text, lang)
    text = " ".join(text.casefold().replace("’", "'").split())
    if text.endswith("?"):
        parts = JOIN.split(text, maxsplit=1)
        if len(parts) == 2:
            first = normalize_request(parts[0] + "?", lang)
            if not first.endswith("?") and COMMAND.fullmatch(first):
                text = first + ", " + parts[1][:-1]
    if UNSAFE.search(text) or uncertain_command(text):
        raise Unclear
    text = clean(text)
    if lang == "it":
        text = re.sub(r"^per favore,? |,? (?:per favore|grazie)$", "", text)
    elif lang == "en":
        text = re.sub(r"^please,? |,? (?:please|thanks)$", "", text)
    pair = light_heat_pair(text, lang)
    if pair:
        first, second, location, room = pair
        actions = compound(rows, (f"{first} {location}", second))
        if ({a.row["role"] for a in actions} != {"lights", "heat"}
                or any(room not in a.row["names"] or a.options for a in actions)
                or not actions[0].row["area"] or actions[0].row["area"] != actions[1].row["area"]):
            raise Unclear
        return actions
    request = inventory.parse(text, lang, max_rooms=len(rows))
    if request and request.kind == "invalid":
        raise Unclear
    if request and (not request.rooms or request.kind == "follow"):
        role = request.kind
        pool = rows
        if role == "follow":
            if not listed or request.reference and request.reference != listed.kind:
                raise Unclear
            role = listed.kind
            pool = [r for r in rows if r["id"] in listed.items]
        if role not in ("lights", "heat", "both"):
            raise Unclear
        if incomplete and not request.rooms and (request.kind == "both" or request.kind in incomplete):
            raise Unclear
        selection = ([one(pool, role, name) for name in request.rooms] if request.rooms else
                     [r for r in pool if r["role"] in (("lights", "heat") if role == "both" else (role,))])
        actions = [Action(r, request.action, {}) for r in selection]
    else:
        parts = [direct_clause(part, lang) for part in JOIN.split(text)]
        actions = compound(rows, parts) if len(parts) > 1 else [clause(rows, parts[0])]
    if not actions or len(set(a.row["id"] for a in actions)) != len(actions):
        raise Unclear
    return actions


def locally_resolved(profile, text, lang, listing):
    """Choose the route without fetching device state or dispatching a preview."""
    rows = profile["items"]
    body = clean(text)
    if status_queries.question(body, lang) or sensor(rows, status_queries.read_question_body(body, lang)):
        return True
    try:
        return bool(resolve(rows, text, lang, listing, incomplete=profile.get("incomplete", ())))
    except Unclear:
        return False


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
        ("humidity", r"(?:(?:qual è|a quanto sta) l'umidità|umidità|what(?:'s| is) the humidity|humidity) (.+)"),
    ):
        match = re.fullmatch(pattern, text)
        if match:
            names = set(noun_forms(match[1]))
            matches = matching(rows, role, names)
            if len(matches) != 1:
                raise Unclear
            return matches[0]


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


async def run(coordinator, profile, text, lang, snapshot, dry_run, flight=None, session=None, listing=None,
              *, verified=None):
    if verified and len(verified) > 1 and verified[-1][2]["op"] == "read":
        # Check the final read before sending any writes. After a successful
        # dispatch, refresh it to avoid answering with the preflight state.
        check = await _execute(coordinator, profile, text, lang, snapshot, True, verified=verified[-1:])
        if check.kind != "reply" or check.issues:
            return check
        plan = await _execute(coordinator, profile, text, lang, snapshot, dry_run, flight,
                              session, listing, verified=verified[:-1])
        if plan.kind == "action":
            if dry_run:
                plan.text += " Then read the requested status." if lang == "en" else " Poi leggi lo stato richiesto."
            elif coordinator._current(snapshot):
                read = await _execute(coordinator, profile, text, lang, snapshot, False, flight,
                                      session, verified=verified[-1:])
                plan.text += " " + read.text
                plan.issues.extend(read.issues)
                plan._listen_for_followup = getattr(read, "_listen_for_followup", False)
        return plan
    return await _execute(coordinator, profile, text, lang, snapshot, dry_run, flight, session, listing,
                          verified=verified)


async def _execute(coordinator, profile, text, lang, snapshot, dry_run, flight=None, session=None, listing=None,
                   *, verified=None):
    from conversation import Plan
    from home_extras import _pending_items
    state = coordinator.state
    en = lang == "en"
    rows = profile["items"]
    raw = text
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
        query = status_queries.question(text, lang) if verified is None else None
        if verified and verified[0][1].endswith("_on"):
            from catalog_planner import status_kind
            query = status_kind(verified[0][1], text)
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
        reading = sensor(rows, status_queries.read_question_body(text, lang)) if verified is None else None
        if verified and verified[0][1] in ("temperature", "humidity"):
            reading = next(r for r in rows if r["id"] == verified[0][0])
        if reading:
            live = checked(reading, info, available)
            unit = live.attributes.get("unit_of_measurement")
            if unit not in (("°C", "°F") if reading["role"] == "temperature" else ("%",)):
                raise Unclear
            return reply(f"{reading['names'][0]}: {float(live.state):g} {unit}.")
        item = re.fullmatch(r"(aggiungi|completa|add|complete) (.{1,100}?) (?:alla lista della spesa|dalla lista della spesa|to the shopping list|on the shopping list)", text)
        if verified is not None:
            from catalog_planner import direct_actions
            actions = direct_actions(rows, verified)
        elif item or text in ("lista della spesa", "leggi la lista della spesa", "what's on the shopping list", "read the shopping list"):
            todo = next((r for r in rows if r["role"] == "shopping"), None)
            if not todo or re.search(r"\b(?:e|and|non|not)\b", text) or item and uncertain_command(raw):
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
            actions = resolve(rows, raw, lang, listing, incomplete=profile.get("incomplete", ()))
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
        brief = len(actions) == 1 and actions[0].row["role"] == "lights" and not actions[0].options
        message = ("Got it." if en else "Ricevuto.") if brief else ("Accepted: " if en else "Accettato: ") + summary
        command = summary if all(a.row["role"] != "shopping" for a in actions) else ""
        return reply(message, "action", targets=ids, results=results, command=command)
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

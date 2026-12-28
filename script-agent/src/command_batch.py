"""Split compound commands and describe the complete, validated action list."""
from script_bindings import BINDINGS, SECOND
import asyncio
import re
import unicodedata

import room_heating as heating
from request_phrasing import light_heat_pair
import studio_white
from named_devices import _MAIN_LIGHTS, _STUDIO_LIGHT, _HOBBY_LIGHT, _CORRIDOR_GROUP

YES = re.compile(r"(?:s[iì](?:,? confermo)?|confermo)[.!]?", re.I)
_VERB = r"(?:accendi|spegni|imposta|metti|mettiamo|porta|regola|attiva|disattiva|alza|abbassa)"
_START = re.compile(rf"\b{_VERB}\b")
_EN_START = re.compile(r"\b(?:turn|switch|set|dim|raise|lower)\b")
_JOIN_IT = re.compile(
    r"\s*(?:[,;](?!\d)|[.!](?=\s+\w))\s*(?:ed? )?(?:(?:poi|quindi|infine) )?"
    r"|\s+(?:ed?(?: poi| anche| infine| quindi)?|poi|quindi|infine)\s+(?!mezz[oa]\b)"
)
_JOIN_EN = re.compile(
    r"\s*(?:[,;](?!\d)|[.!](?=\s+\w))\s*(?:and )?(?:(?:then|finally) )?"
    r"|\s+(?:and(?: then| finally)?|then|finally)\s+(?!a half\b)"
)
_TRAILING_JOIN = re.compile(r"\s(?:e|ed|poi|anche|quindi|infine|and|then|finally)[.!,;?…]*$")
_READ = {
    "it": re.compile(r"(?:dimmi|controlla|leggi|verifica|qual è)\b"),
    "en": re.compile(r"(?:tell me|check|read|show me|what is|what's)\b"),
}
_UNSAFE = re.compile(
    r"\b(?:non|no|mai|senza|evita|evitare|forse|magari|se|qualora|tranne|eccetto|salvo|"
    r"quando|dopo|finché|purché|not|never|maybe|perhaps|without|avoid|if|unless|except|"
    r"when|whenever|once|before|after|until|provided)\b|don['’]t\b"
)
_LIGHTS = {target: f"la luce {prep} {name}"
           for name, (_, prep, _, target, _) in _MAIN_LIGHTS.items() if name != "soggiorno"}
_LIGHTS.update({_STUDIO_LIGHT: "la luce dello Studio", _HOBBY_LIGHT: "la luce dello " + SECOND.title(),
                _CORRIDOR_GROUP: "le luci del corridoio"})
_WHITE = {2700: "bianco caldo", 4000: "bianco neutro", 6500: "bianco freddo"}
_HEAT_ONLY = re.compile(r"(?:accendi|spegni|attiva|disattiva) (?:il )?(?:riscaldamento|termosifone)")
_LIGHT_NOUN = re.compile(r"(?:(?:imposta|metti|accendi|spegni|regola|porta) )?(?:la )?(?:luce|lampada)\b")
_ROOM_LIGHTS = {label: (room, lamp) for label, (_, _, room, lamp, _) in _MAIN_LIGHTS.items()
                if room in heating.ROOMS and label not in ("veranda", "piantana")}
_IT_ROOMS = frozenset(_ROOM_LIGHTS) | {"cucina"}
_EN_ROOMS = {"study": "studio", "second study": SECOND, "office": "studio", "second office": SECOND,
             "bedroom": "camera da letto", "living room": "soggiorno", "bathroom": "bagno",
             "hallway": "corridoio", "kitchen": "cucina"}
_EN_ROOM_NAMES = {room.replace(" ", "_"): label for label, room in _EN_ROOMS.items() if not label.endswith("office")}
_EN_LIGHTS = {
    **{_MAIN_LIGHTS[room][3]: f"the {label} light" for label, room in _EN_ROOMS.items()
       if not label.endswith("office")},
    _MAIN_LIGHTS["piantana"][3]: "the floor lamp",
    _MAIN_LIGHTS["veranda"][3]: "the veranda light",
    _CORRIDOR_GROUP: "the hallway lights",
    BINDINGS["outside"]: "the outside light",
}
_EN_WHITE = {2700: "warm white", 4000: "neutral white", 6500: "cool white"}
_ROOM_LABELS = {"it": _IT_ROOMS, "en": _EN_ROOMS}
_IT_LOCATION = r"(?:in|nel|nello|nella|di|del|dello|della) "
_IT_HEAT = r"(?:il |i )?(?:riscaldamento|termosifon[ei]|radiator[ei]|calorifer[ei])"
_IT_QUALIFIED_LIGHT = re.compile(rf"(?:la )?(luce|lampada|lampadina) {_IT_LOCATION}(.+)")
_EN_SWITCH = re.compile(r"(?P<verb>turn|switch) (?P<action>on|off) (?P<target>.+)")
_EN_PARTICLE = re.compile(
    r"(?P<verb>turn|switch) (?P<target>.+?) (?P<action>on|off)(?P<location> in .+)?"
)
_EN_HEAT = re.compile(r"(?:the )?(?:heating|radiators?) in (?:the )?(?P<room>.+)")
_EN_ATTRIBUTIVE_HEAT = re.compile(r"(?:the )?(?P<room>.+) (?P<noun>heating|radiators?)")
_EN_LIGHT = re.compile(r"(?:the )?(?P<noun>lights?|lamps?) in (?:the )?(?P<room>.+)")
_EN_ATTRIBUTIVE_LIGHT = re.compile(r"(?:the )?(?P<room>.+) (?P<noun>lights?|lamps?)")
_EN_BARE_LIGHT = re.compile(r"(?P<light>(?:(?:turn|switch) (?:on|off)|set) (?:the )?(?:light|lamp))"
                            r"(?P<setting> to (?:white|warm white|neutral white|cool white))?")


def _room_label(text, lang):
    if lang == "it":
        text = re.sub(rf"^(?:{_IT_LOCATION})?(?:(?:il|lo|la) )?", "", text)
    else:
        text = re.sub(r"^(?:in )?(?:the )?", "", text)
    return text if text in _ROOM_LABELS[lang] else None


def has_next_command(text, language):
    """Distinguish another explicit command from a list of heating zones."""
    lang = (language or "").lower().replace("_", "-").split("-")[0]
    if lang not in _READ:
        return False
    start, join = (_START, _JOIN_IT) if lang == "it" else (_EN_START, _JOIN_EN)
    clauses = join.split(" ".join(text.casefold().split()))
    return any(start.match(_ordered(part, lang)) or _READ[lang].match(part)
               for part in clauses[1:])


def split(text, language):
    """Return spoken clauses in order, or an empty tuple for an unsafe list."""
    lang = (language or "").lower().replace("_", "-").split("-")[0]
    if lang not in _ROOM_LABELS:
        return None
    # A pause before a shade or percentage and a spoken decimal are not lists.
    from studio_palette import description
    import studio_combo
    import light_levels
    from action_validation import uncertain_command

    clean = " ".join(unicodedata.normalize("NFC", text).casefold().split()).removesuffix(".").removesuffix("!")
    start, join = (_START, _JOIN_IT) if lang == "it" else (_EN_START, _JOIN_EN)
    if lang == "it" and (description(clean) or studio_combo.parse(clean) or light_levels.parse(clean)):
        return None
    if _TRAILING_JOIN.search(clean) and start.search(clean):
        return ()

    pair = light_heat_pair(clean, lang)
    if pair:
        # Reuse the two-command path, including its exact lamp and heating target checks.
        first, second, _, room = pair
        label = _EN_ROOMS.get(room) if lang == "en" else room
        return (first, second) if label in _ROOM_LIGHTS else ()

    room = None
    if clean.startswith("in "):
        # Match the longest complete room at the head of the sentence.
        for label in sorted(_ROOM_LABELS[lang], key=len, reverse=True):
            prefix = re.match(rf"^in {'(?:the )?' if lang == 'en' else ''}{re.escape(label)},? ", clean)
            if prefix and start.match(_ordered(clean[prefix.end():], lang)):
                room, clean = label, clean[prefix.end():]
                break

    pieces = join.split(clean)
    if len(pieces) == 1:
        return () if len(start.findall(clean)) > 1 else None
    if not (start.search(clean) or lang == "it" and (
            "%" in clean or "per cento" in clean or any(description(p) for p in pieces))):
        return None
    if (not 2 <= len(pieces) <= 8 or _UNSAFE.search(clean)
            or any(unicodedata.category(char) == "Cf" for char in text)):
        return ()

    pieces = [_ordered(piece.strip(), lang) for piece in pieces]
    if lang == "en":
        _distribute_lights(pieces)
    result = []
    for piece in pieces:
        reading = _READ[lang].match(piece)
        if not piece or (not reading and uncertain_command(piece)):
            return ()
        if reading:
            if len(result) == 1:
                piece = _read_reference(piece, result[0], lang)
        elif room:
            piece = _with_location(piece, room, lang)
        elif not start.match(piece) and not (lang == "it" and (
                _light_setting(piece) or light_levels.candidate(piece))):
            piece = _inherit(result[-1], piece, lang) if result else None
        if not piece:
            return ()
        result.append(piece)
    return tuple(result)


def _ordered(piece, lang):
    if lang == "en":
        return re.sub(r"^first,? | first$", "", piece)
    piece = re.sub(r"^prima,? ", "", piece)
    return re.sub(rf"^({_VERB}) prima ", r"\1 ", piece)


def _distribute_lights(pieces):
    # In 'the kitchen and hallway lights', the shared noun applies once per room.
    for index, piece in enumerate(pieces):
        switch = _EN_SWITCH.fullmatch(piece)
        if not switch or not (first := _room_label(switch["target"], "en")):
            continue
        rooms = [first]
        for end in range(index + 1, len(pieces)):
            fragment = pieces[end]
            plural = fragment.endswith(" lights")
            label = _room_label(fragment.removesuffix(" lights"), "en")
            if not label or fragment.startswith("in ") or label in rooms:
                break
            rooms.append(label)
            if plural:
                prefix = f"{switch['verb']} {switch['action']} the "
                pieces[index:end + 1] = [f"{prefix}{room} light" for room in rooms]
                break


def _inherit(previous, fragment, lang):
    """Carry an action only into a complete, compatible target fragment."""
    room = _room_label(fragment, lang)
    if lang == "it":
        verb, _, target = previous.partition(" ")
        heat = re.fullmatch(rf"({_IT_HEAT}) {_IT_LOCATION}(.+)", target)
        if heat and verb in ("accendi", "spegni", "attiva", "disattiva"):
            return f"{verb} {heat[1]} in {room}" if room and _room_label(heat[2], lang) else None
        if verb not in ("accendi", "spegni"):
            return None
        explicit = _IT_QUALIFIED_LIGHT.fullmatch(fragment)
        light = _IT_QUALIFIED_LIGHT.fullmatch(target)
        if light and _room_label(light[2], lang):
            if explicit and _room_label(explicit[2], lang):
                return f"{verb} {fragment}"
            return f"{verb} {light[1]} in {room}" if room else None
        bare = re.sub(r"^(?:la|il|lo) ", "", target)
        other = re.sub(r"^(?:la|il|lo) ", "", fragment)
        if (_room_label(target, lang) or bare in _MAIN_LIGHTS or bare == "scrivania") and (
                room or other in _MAIN_LIGHTS or other == "scrivania" or
                explicit and _room_label(explicit[2], lang)):
            return f"{verb} {fragment}"
        return None
    if switch := _EN_SWITCH.fullmatch(previous):
        verb, action, target = switch.group("verb", "action", "target")
        prefix = f"{verb} {action} "
        if room and (heat := _EN_HEAT.fullmatch(target)) and _room_label(heat["room"], lang):
            return f"{prefix}{target.rsplit(' in ', 1)[0]} in the {room}"
        if room and (heat := _EN_ATTRIBUTIVE_HEAT.fullmatch(target)) and _room_label(heat["room"], lang):
            return f"{prefix}the {heat['noun']} in the {room}"
        light = _EN_LIGHT.fullmatch(target) or _EN_ATTRIBUTIVE_LIGHT.fullmatch(target)
        explicit = _EN_LIGHT.fullmatch(fragment) or _EN_ATTRIBUTIVE_LIGHT.fullmatch(fragment)
        if light and _room_label(light["room"], lang):
            if explicit and _room_label(explicit["room"], lang):
                return prefix + fragment
            if room and light["noun"] in ("light", "lamp"):
                return f"{prefix}the {light['noun']} in the {room}"
        if _room_label(target, lang) and (room or explicit and _room_label(explicit["room"], lang)):
            return prefix + fragment
    if room and (switch := _EN_PARTICLE.fullmatch(previous)) and switch["location"] and (
            switch["target"] in ("the light", "light", "the lamp", "lamp")
            and _room_label(switch["location"].strip(), lang)):
        return f"{switch['verb']} {switch['target']} {switch['action']} in the {room}"
    return None


def _with_location(piece, room, lang):
    # A leading location can fill only an unqualified target with a known noun.
    if lang == "it":
        nouns = r"(?:la )?(?:luce|lampada)|(?:la |l['’])?(?:ventola|aspiratore)|" + _IT_HEAT
        if re.fullmatch(rf"{_VERB} (?:{nouns})", piece):
            return f"{piece} in {room}"
        qualified = re.fullmatch(rf"{_VERB} (?:{nouns}) {_IT_LOCATION}(.+)", piece)
        return piece if qualified and _room_label(qualified[1], lang) == room else None
    setting = _EN_BARE_LIGHT.fullmatch(piece)
    if setting and piece.startswith("set ") and setting["setting"]:
        return f"{setting['light']} in the {room}{setting['setting']}"
    switch = _EN_SWITCH.fullmatch(piece) or _EN_PARTICLE.fullmatch(piece)
    if not switch:
        return piece if _english_light_room(piece) == room else None
    nouns = r"(?:light|lamp|(?:extractor )?fan|heating|radiator)"
    target = switch["target"] + (switch.groupdict().get("location") or "")
    if re.fullmatch(rf"(?:the )?{nouns}", target):
        return f"{piece} in the {room}"
    qualified = re.fullmatch(rf"(?:the )?(?:{nouns} in (?:the )?(?P<after>.+)|(?P<before>.+) {nouns})", target)
    return piece if qualified and _room_label(qualified["after"] or qualified["before"], lang) == room else None


def _read_reference(piece, previous, lang):
    """Expand a locative reference only from a complete preceding light clause."""
    if lang == "it":
        heat = heating.control_request(previous)
        if piece == "dimmi in quali stanze è acceso" and heat and "riscaldamento" in previous.split():
            return piece + " il riscaldamento" if _room_label(heat[1], lang) else piece
        if not re.fullmatch(r"dimmi che temperatura c['’]è (?:lì|là)", piece):
            return piece
        verb, _, target = previous.partition(" ")
        light = _IT_QUALIFIED_LIGHT.fullmatch(target) if verb in ("accendi", "spegni") else None
        room = _room_label(light[2], lang) if light else None
        return f"dimmi che temperatura c'è in {room}" if room else piece
    if piece == "tell me the temperature in there":
        room = _english_light_room(previous)
        return f"tell me the temperature in the {room}" if room else piece
    return piece


def _english_light_room(piece):
    switch = _EN_SWITCH.fullmatch(piece)
    if switch:
        phrase = switch["target"]
    else:
        setting = re.fullmatch(r"set (.+) to [\w %]+", piece)
        particle = _EN_PARTICLE.fullmatch(piece)
        phrase = (setting[1] if setting else
                  particle["target"] + (particle["location"] or "") if particle else "")
    lamp = _EN_LIGHT.fullmatch(phrase) or _EN_ATTRIBUTIVE_LIGHT.fullmatch(phrase)
    return _room_label(lamp["room"], "en") if lamp else None


def shared_room(parts):
    """Fill a missing room in a light/heating pair and pin both expected targets."""
    if len(parts) != 2:
        return parts, ()
    for light_index in (0, 1):
        light, heat = parts[light_index], parts[1 - light_index]
        if _EN_START.match(light) and _EN_START.match(heat):
            result = _english_shared_room(light, heat)
            if result:
                light, heat, lamp, room = result
                return ((light, heat), (lamp, room)) if light_index == 0 else ((heat, light), (room, lamp))
            continue
        noun = _LIGHT_NOUN.match(light)
        if not noun:
            continue
        control = heating.control_request(heat)
        if control and control[1] in _ROOM_LIGHTS:
            label = control[1]
            # Only fill a bare noun or an unqualified color / percentage.
            # Explicit room names, including a different room, stay untouched.
            suffix = light[noun.end():]
            candidate = f"{noun[0]} in {label}{suffix}"
            if suffix and not _light_setting(candidate):
                continue
            light = candidate
        elif _HEAT_ONLY.fullmatch(heat):
            # Require the light itself to name a room, never infer it from a device alias.
            names = [name for name in _ROOM_LIGHTS if re.search(rf"\b{name}\b", light)]
            if not names:
                continue
            label = max(names, key=len)
            if any(name not in label for name in names):
                continue
            heat += f" in {label}"
        else:
            continue
        room, lamp = _ROOM_LIGHTS[label]
        if light_index == 0:
            return (light, heat), (lamp, room)
        return (heat, light), (room, lamp)
    return parts, ()


def _english_shared_room(light, heat):
    switch = _EN_SWITCH.fullmatch(heat) or _EN_PARTICLE.fullmatch(heat)
    if not switch:
        return None
    target = switch["target"] + (switch.groupdict().get("location") or "")
    qualified = _EN_HEAT.fullmatch(target) or _EN_ATTRIBUTIVE_HEAT.fullmatch(target)
    if qualified and qualified["room"] in _EN_ROOMS:
        label = qualified["room"]
        bare = _EN_BARE_LIGHT.fullmatch(light)
        if not bare or light.startswith("set ") != bool(bare["setting"]):
            return None
        light = f"{bare['light']} in the {label}{bare['setting'] or ''}"
    elif re.fullmatch(r"(?:the )?(?:heating|radiator)", target):
        label = _english_light_room(light)
        heat = f"{heat} in the {label}"
    else:
        return None
    rule = _ROOM_LIGHTS.get(_EN_ROOMS.get(label))
    return (light, heat, rule[1], rule[0]) if rule else None


def _light_setting(candidate):
    from studio_palette import description
    import light_levels
    import studio_combo

    return bool(studio_white.preset(candidate) or description(candidate)
                or studio_combo.parse(candidate) or light_levels.parse(candidate))


def describe(plan, language="it"):
    """Speak the selected targets and parameters from the validated plan."""
    call, target = plan.calls[0], plan.targets[0]
    params = call.variables
    if _english(language):
        return _english_description(plan, call, target)
    if plan.source in ("studio-color", "studio-color-gemma", "studio-combo", "light-level"):
        return plan._command
    if plan.source == "studio-white":
        return "Imposta la luce dello Studio su " + _WHITE[params["kelvin"]]
    action = params.get("action")
    verb = {"on": "Accendi", "off": "Spegni"}.get(action)
    if call.tool_id in heating.HEATING_TOOLS:
        room = target.replace("_", " ")
        if call.tool_id == heating.CONTROL:
            return f"{verb} il riscaldamento in {room}"
        value = str(params["temperatura"]).replace(".", ",")
        return f"Imposta la temperatura in {room} a {value} gradi"
    if plan.source == "kitchen-led" and verb:
        return f"{verb} il LED della cucina"
    if target == "switch.ventola_bagno" and verb:
        return f"{verb} la ventola del bagno" + (" per 15 minuti" if action == "on" else "")
    if target in _LIGHTS and verb:
        return f"{verb} {_LIGHTS[target]}"
    if plan._direct_light:
        return plan._command
    # A room script must never substitute an area for one requested lamp.
    if target.startswith("light."):
        return plan._command
    return ""


def _english_description(plan, call, target):
    params = call.variables
    verb = {"on": "Turn on", "off": "Turn off"}.get(params.get("action"))
    if call.tool_id in heating.HEATING_TOOLS:
        room = _EN_ROOM_NAMES.get(target, target.replace("_", " "))
        if call.tool_id == heating.CONTROL:
            return f"{verb} the heating in the {room}"
        return f"Set the temperature in the {room} to {params['temperatura']} degrees"
    if plan.source == "kitchen-led" and verb:
        return f"{verb} the kitchen LED"
    if target == "switch.ventola_bagno" and verb:
        duration = " for 15 minutes" if params["action"] == "on" else ""
        return f"{verb} the bathroom fan{duration}"
    direct = plan._direct_light
    light = _EN_LIGHTS.get(direct.light if direct else target)
    if direct:
        light = light or f"the light in {direct.label}"
        return f"{'Turn on' if direct.level else 'Turn off'} {light}"
    if light and verb:
        return f"{verb} {light}"
    if light:
        settings = []
        if "kelvin" in params:
            kelvin = params["kelvin"]
            settings.append(_EN_WHITE.get(kelvin, f"{kelvin} kelvin"))
        if "tonalita" in params:
            settings.append(f"hue {params['tonalita']} degrees and saturation {params['saturazione']}%")
        if "luminosita" in params:
            settings.append(f"{params['luminosita']}% brightness")
        if settings:
            return f"Set {light} to " + " and ".join(settings)
    return plan._command if target.startswith("light.") else ""


def _english(language):
    return (language or "").lower().replace("_", "-").split("-")[0] == "en"


def joined(labels, language="it"):
    values = [value[0].lower() + value[1:] for value in labels]
    if len(values) == 1:
        return values[0]
    return ", ".join(values[:-1]) + (" and " if _english(language) else " e ") + values[-1]


def _matches(states, target, call):
    params = call.variables
    if call.tool_id == heating.SETPOINT:
        row = states.get("input_number.temperatura_obiettivo_" + target, {})
        return float(row.get("state")) == params["temperatura"]
    if call.tool_id == heating.CONTROL:
        target = "input_boolean.controllo_temperatura_" + target
    row = states.get(target, {})
    expected = "off" if params.get("luminosita") == 0 else params.get("action", "on")
    if row.get("state") != expected:
        return False
    attrs = row.get("attributes") or {}
    if target == _CORRIDOR_GROUP:
        from named_devices import _CORRIDOR_MEMBERS
        if set(attrs.get("entity_id", ())) != set(_CORRIDOR_MEMBERS):
            return False
        if any(not _matches(states, member, call) for member in _CORRIDOR_MEMBERS):
            return False
    if expected == "off":
        return True
    if "luminosita" in params and abs(attrs["brightness"] * 100 / 255 - params["luminosita"]) > 1:
        return False
    if "kelvin" in params:
        return (attrs.get("color_mode") == "color_temp"
                and abs(attrs["color_temp_kelvin"] - params["kelvin"]) <= 50)
    if "tonalita" in params:
        hue, saturation = attrs["hs_color"]
        return (attrs.get("color_mode") in ("hs", "xy", "rgb", "rgbw", "rgbww")
                and abs((hue - params["tonalita"] + 180) % 360 - 180) <= 5
                and abs(saturation - params["saturazione"]) <= 5)
    return True


async def outcome(hass, plan, language="it"):
    """Distinguish accepted scripts from independently observed HA state."""
    en = _english(language)
    count = sum(item["status"] == "accepted" for item in plan.results)
    if not count:
        return plan.text + (" I sent no further commands." if en else " Non ho inviato gli altri comandi.")
    labels = plan._labels[:count]
    summary = joined(labels, language)
    if plan.kind == "error":
        failed = plan._labels[count]
        if en:
            message = f"Home Assistant accepted the previous commands, ‘{summary}’. ‘{failed}’ failed. {plan.text}"
        else:
            message = f"Home Assistant ha accettato i comandi precedenti, «{summary}». "
            message += f"Per «{failed}» ho riscontrato un problema. {plan.text}"
        if len(labels) + 1 < len(plan.calls):
            message += " I sent no further commands." if en else " Non ho inviato i comandi successivi."
        return message
    try:
        async with asyncio.timeout(1.25):
            for delay in (0, 0.2):
                if delay:
                    await asyncio.sleep(delay)
                rows = await hass._registry_command({"type": "get_states"})
                if not isinstance(rows, list):
                    break
                states = {row["entity_id"]: row for row in rows}
                if all(_matches(states, route.light if route else target, call)
                       for route, target, call in zip(plan._routes, plan.targets, plan.calls, strict=True)):
                    if hasattr(plan, "_verified_reply"):
                        return plan._verified_reply
                    if en:
                        if all(label.startswith(("Turn ", "Set ")) for label in labels):
                            done = [label.replace("Turn ", "Turned ", 1) if label.startswith("Turn ") else label
                                    for label in labels]
                            return f"I {joined(done, language)}."
                        return f"I verified these commands in Home Assistant, ‘{summary}’."
                    verbs = {"Accendi": "acceso", "Spegni": "spento", "Imposta": "impostato"}
                    if all(label.split()[0] in verbs for label in labels):
                        done = [verbs[label.split()[0]] + " " + label.split(" ", 1)[1] for label in labels]
                        return "Ho " + joined(done) + "."
                    return f"Ho verificato in Home Assistant i comandi «{summary}»."
    except Exception:
        # A failed observation cannot turn an accepted write into a retry.
        pass
    if hasattr(plan, "_unverified_reply"):
        return plan._unverified_reply
    if en:
        return f"Home Assistant accepted ‘{summary}’. I couldn’t verify the final state."
    return f"Home Assistant ha accettato «{summary}». Stato finale non verificato."

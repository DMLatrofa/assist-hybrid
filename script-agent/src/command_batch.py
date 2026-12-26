"""Italian compound commands. Resolve and describe the complete, validated action list."""
from script_bindings import SECOND
import asyncio
import re

import room_heating as heating
import studio_white
from named_devices import _MAIN_LIGHTS, _STUDIO_LIGHT, _HOBBY_LIGHT, _CORRIDOR_GROUP

YES = re.compile(r"(?:s[iì](?:,? confermo)?|confermo)[.!]?", re.I)
_VERB = r"(?:accendi|spegni|imposta|metti|mettiamo|porta|regola|attiva|disattiva|alza|abbassa)"
_START = re.compile(rf"\b{_VERB}\b")
_HOME = re.compile(r"\b(?:luce|luci|lampada|scrivania|piantana|corridoio|led|studio|ventola|riscaldamento)\b")
_JOIN = re.compile(
    r"\s*(?:[,;](?!\d)|[.!](?=\s+\w))\s*(?:(?:e |ed )?(?:poi |quindi )?)"
    r"|\s+(?:e(?:d)?(?: poi| anche)?|poi|quindi)\s+(?!mezz[oa]\b)"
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


def split(text, language):
    """None is a single turn. Empty means the list is incomplete or unsafe."""
    if (language or "").lower().replace("_", "-").split("-")[0] != "it":
        return None
    clean = " ".join(text.casefold().split()).removesuffix(".").removesuffix("!")
    if not (_START.search(clean) or _HOME.search(clean)):
        return None
    if re.search(r"\s(?:e|ed|poi|anche|quindi)[.!,;?…]*$", clean):
        return ()
    # A pause before a shade or percentage and a spoken decimal are not lists.
    from studio_palette import description
    import studio_combo
    import light_levels
    if description(clean) or studio_combo.parse(clean) or light_levels.parse(clean):
        return None
    pieces = _JOIN.split(clean)
    if len(pieces) == 1:
        return () if len(_START.findall(clean)) > 1 else None
    if not (_START.search(clean) or "%" in clean or "per cento" in clean
            or any(description(p) for p in pieces)):
        return None
    from action_validation import uncertain_command
    if not 2 <= len(pieces) <= 8 or uncertain_command(text):
        return ()
    result = []
    carry = None
    for piece in pieces:
        piece = piece.strip()
        if not piece:
            return ()
        if (carry and not _START.match(piece) and not description(piece)
                and studio_white.preset(piece) is None
                and not light_levels.candidate(piece) and not studio_combo.parse(piece)):
            piece = f"{carry} {piece}"
        verb = piece.partition(" ")[0]
        # A bare room may inherit a light verb, never a fan or heater's verb.
        carry = (verb if verb in ("accendi", "spegni")
                 and not re.search(r"\b(riscaldamento|ventola|led|valvola|termosifone)\b", piece)
                 else None)
        result.append(piece)
    return tuple(result)


def shared_room(parts):
    """Fill a missing room in a light/heating pair and pin both expected targets."""
    if len(parts) != 2:
        return parts, ()
    for light_index in (0, 1):
        light, heat = parts[light_index], parts[1 - light_index]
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


def _light_setting(candidate):
    from studio_palette import description
    import light_levels
    import studio_combo

    return bool(studio_white.preset(candidate) or description(candidate)
                or studio_combo.parse(candidate) or light_levels.parse(candidate))


def describe(plan):
    """Speak selected targets and parameters, not untrusted model prose."""
    call, target = plan.calls[0], plan.targets[0]
    params = call.variables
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


def joined(labels):
    values = [value[0].lower() + value[1:] for value in labels]
    if len(values) == 1:
        return values[0]
    return ", ".join(values[:-1]) + " e " + values[-1]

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


async def outcome(hass, plan):
    """Distinguish accepted scripts from independently observed HA state."""
    count = sum(item["status"] == "accepted" for item in plan.results)
    if not count:
        return plan.text + " Non ho inviato gli altri comandi."
    labels = plan._labels[:count]
    if plan.kind == "error":
        message = f"Home Assistant ha accettato i comandi precedenti, «{joined(labels)}». "
        message += f"Per «{plan._labels[count]}» ho riscontrato un problema. {plan.text}"
        if len(labels) + 1 < len(plan.calls):
            message += " Non ho inviato i comandi successivi."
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
                    verbs = {"Accendi": "acceso", "Spegni": "spento", "Imposta": "impostato"}
                    if all(label.split()[0] in verbs for label in labels):
                        done = [verbs[label.split()[0]] + " " + label.split(" ", 1)[1] for label in labels]
                        return "Ho " + joined(done) + "."
                    return f"Ho verificato in Home Assistant i comandi «{joined(labels)}»."
    except Exception:
        # A failed observation cannot turn an accepted write into a retry.
        pass
    if hasattr(plan, "_unverified_reply"):
        return plan._unverified_reply
    return f"Home Assistant ha accettato «{joined(labels)}». Stato finale non verificato."

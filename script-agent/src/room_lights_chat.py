"""Parse local Italian requests for a room's main light and spoken names."""

import re
import unicodedata

from alias_language import safe_alias


_HELP = (
    "Prova «Per cucina usa Luce veranda», «Aggiungi sala a soggiorno» "
    "oppure «Mostra configurazione»."
)
_CANCEL = re.compile(r"(?:no, )?(?:annulla(?: la modifica)?|lascia perdere)")
_LIST = re.compile(
    r"(?:mostra (?:la )?configurazione|(?:mostra|elenca) (?:le )?"
    r"(?:stanze|luci principali)|quali sono le luci principali|"
    r"come sono configurate le luci|configurazione)"
)
_SET = re.compile(r"per\b *(.*)")
_DEFINE = re.compile(r"(?:da ora in poi,? )?quando dico\b *[,:]? *(.*)")
_EDIT = re.compile(r"(aggiungi|rimuovi)\b *(?:(?:l')?alias\b *)?(.*)")
_RESET = re.compile(r"ripristina\b *(.*)")
_EXTRA_CONTROL_WORDS = re.compile(r"\b(?:accenda|accendiamo|accendete|spegna|spegniamo|spegnete|usa)\b")
_ARTICLE = re.compile(r"^(?:(?:la|il|lo|i|gli|le) |l')")
_LIGHT = re.compile(r"^(?:luce|lampada) ")
_QUOTES = {'"': '"', "'": "'", "«": "»", "“": "”", "‘": "’"}
_OPERATIONS = {"set", "define", "add", "remove", "reset"}
_FIELDS = {"room", "alias", "destination"}


def _key(value):
    normalized = unicodedata.normalize("NFC", value).casefold().replace("’", "'").replace("‘", "'")
    return " ".join(normalized.split())


def _literal(value):
    value = value.strip().rstrip(",:").rstrip()
    if len(value) >= 2 and _QUOTES.get(value[0]) == value[-1]:
        return value[1:-1].strip()
    return value


def _name(value):
    return _ARTICLE.sub("", _key(_literal(value)))


def _parts(body, separator, *, required=False):
    """Split at a single delimiter with literal fields on either side."""
    delimiters = list(re.finditer(rf"(?<!\S){separator}(?=$|\s|[:,])", body))
    if not delimiters and not required:
        return _literal(body), ""
    parts = []
    for match in delimiters:
        left = _literal(body[:match.start()])
        right = _literal(body[match.end():].lstrip(" ,:"))
        if all(not item or safe_alias(item) for item in (left, right)):
            parts.append((left, right))
    if len(parts) == 1:
        return parts[0]
    return None


def _definition(body):
    # The quoted phrase may include the verb of a short spoken command.
    # Check the phrase without that verb when finding the delimiter.
    body = re.sub(r"^([\"'«“‘]?)accendi +", r"\1", body)
    return _parts(body, "intendo")


def _request(text):
    if match := _SET.fullmatch(text):
        if parts := _parts(match[1], "usa", required=True):
            return dict(operation="set", room=parts[0], destination=parts[1])
    elif match := _DEFINE.fullmatch(text):
        if parts := _definition(match[1]):
            return dict(operation="define", alias=_name(parts[0]), destination=parts[1])
    elif match := _EDIT.fullmatch(text):
        operation, separator = ("add", "a") if match[1] == "aggiungi" else ("remove", "da")
        if parts := _parts(match[2], separator):
            return dict(operation=operation, alias=_name(parts[0]), room=parts[1])
    elif match := _RESET.fullmatch(text):
        return dict(operation="reset", room=_literal(match[1]))
    return None


def _rooms_named(rooms, name):
    key = _name(name)
    return [room for room in rooms
            if key in {_name(label) for label in (room["name"], *room["aliases"])}]


def _lights_named(rooms, name, *, exact_only=False):
    key = _name(name)
    lights = [(room, light) for room in rooms for light in room["options"]]
    exact = [(room, light) for room, light in lights if key == _name(light["name"])]
    if exact or exact_only:
        return exact
    short = _LIGHT.sub("", key)
    return [(room, light) for room, light in lights
            if short == _LIGHT.sub("", _name(light["name"]))]


def _message(message):
    return {"message": message}


def _ask(request, field, message):
    return {"message": message, "pending": {**request, "field": field}}


def _choices(labels):
    return ", ".join(f"«{label}»" for label in dict.fromkeys(labels))


def _ask_light(request, room=None, *, retry=False):
    if not room:
        return _ask(request, "destination", "A quale luce principale o stanza ti riferisci?")
    if not room["options"]:
        return _message(f"Nessuna luce principale disponibile per {room['name']}.")
    names = _choices(light["name"] for light in room["options"])
    question = f"Quale luce principale vuoi per {room['name']}?"
    if retry:
        question = f"Indica una sola luce disponibile per {room['name']}."
    return _ask(request, "destination", f"{question} Scegli tra {names}.")


def _current_light(room):
    return next((light for light in room["options"] if light["id"] == room["target"]), None)


def _configuration(rooms):
    if not rooms:
        return _message("Nessuna stanza configurabile è disponibile.")
    lines = []
    for room in rooms:
        light = _current_light(room)
        current = light["name"] if light else "luce principale non disponibile"
        lines.append(f"{room['name']} usa {current}. Nomi brevi {_choices(room['aliases'])}.")
    return _message("\n".join(lines))


def _change(room, light, aliases):
    if not light:
        return _message(f"Scegli prima una luce principale per {room['name']}.")
    return {
        "message": f"Per {room['name']}, la luce principale sarà {light['name']} "
                   f"per tutti i nomi brevi {_choices(aliases)}.",
        "change": {"area": room["id"], "target": light["id"], "aliases": aliases},
    }


def _update_alias(operation, room, light, alias, owners):
    if any(owner["id"] != room["id"] for owner in owners):
        return _message(f"Il nome «{alias}» è già associato a un'altra stanza.")
    aliases = list(room["aliases"])
    existing = [label for label in aliases if _name(label) == alias]
    if operation == "remove":
        if not existing:
            return _message(f"«{alias}» non è un nome breve di {room['name']}.")
        aliases = [label for label in aliases if label not in existing]
        if not aliases:
            return _message(f"Mantieni almeno un nome breve per {room['name']}.")
    elif not existing:
        aliases.append(alias)
    elif operation == "add":
        return _message(f"«{alias}» è già un nome breve di {room['name']}.")
    return _change(room, light, aliases)


def _resolve(request, rooms):
    operation = request["operation"]
    alias = request.get("alias", "")
    area = request.get("room", "")
    destination = request.get("destination", "")
    if operation in {"define", "add", "remove"} and not alias:
        return _ask(request, "alias", "Quale nome breve vuoi usare?" if operation != "remove"
                    else "Quale nome breve vuoi rimuovere?")

    owners = _rooms_named(rooms, alias) if alias else []
    matches = _rooms_named(rooms, area) if area else []
    if area and len(matches) != 1:
        choices = _choices(room["name"] for room in matches or rooms)
        return _ask(request, "room", f"Quale stanza intendi? Scegli tra {choices}."
                    if choices else "Nessuna stanza configurabile è disponibile.")
    room = matches[0] if area else None

    if operation != "define" and not room:
        return _ask(request, "room", "Quale stanza vuoi configurare?")
    if operation == "reset":
        if not room["custom"]:
            return _message(f"{room['name']} usa già le impostazioni predefinite.")
        return {"message": f"Ripristinare le impostazioni predefinite di {room['name']}?",
                "change": {"area": room["id"], "reset": True}}
    if operation in {"add", "remove"}:
        return _update_alias(operation, room, _current_light(room), alias, owners)

    if operation == "define" and not room and len(owners) == 1:
        room = owners[0]
        request = {**request, "room": room["name"]}
    if not destination:
        return _ask_light(request, room)

    # A room named in a definition keeps its current light. A light named
    # directly can change the main light for the whole room.
    scope = [room] if room else rooms
    named_rooms = _rooms_named(scope, destination) if operation == "define" else []
    lights = _lights_named(scope, destination, exact_only=bool(named_rooms))
    if named_rooms:
        destinations = {item["id"]: item for item in named_rooms}
        destinations.update((item["id"], item) for item, _ in lights)
        if len(destinations) > 1:
            choices = _choices(item["name"] for item in destinations.values())
            return _ask(request, "room", f"Quale stanza intendi? Scegli tra {choices}.")
        selected = named_rooms[0]
        current = _current_light(selected)
        if lights and (len(lights) != 1 or current != lights[0][1]):
            return _ask_light(request, selected, retry=True)
        return _update_alias(operation, selected, current, alias, owners)
    if len(lights) == 1:
        selected, light = lights[0]
        if operation == "set":
            return _change(selected, light, list(selected["aliases"]))
        return _update_alias(operation, selected, light, alias, owners)
    if not room and lights:
        destinations = {item["id"]: item for item, _ in lights}
        if len(destinations) == 1:
            return _ask_light(request, next(iter(destinations.values())), retry=True)
        choices = _choices(item["name"] for item in destinations.values())
        return _ask(request, "room", f"Quale stanza intendi? Scegli tra {choices}.")
    return _ask_light(request, room, retry=True)


def _continuation(text, pending):
    if not isinstance(pending, dict):
        return None
    operation = pending.get("operation")
    field = pending.get("field")
    if operation not in _OPERATIONS or field not in _FIELDS:
        return None
    previous = {key: value for key, value in pending.items() if key in _FIELDS}
    if any(not isinstance(value, str) for value in previous.values()):
        return None
    if field == "destination":
        text = re.sub(r"^intendo\b *[,:]? *", "", text)
    if field == "room":
        text = text.removeprefix("per ")
    value = _name(text) if field == "alias" else _literal(text)
    if not safe_alias(value) or _EXTRA_CONTROL_WORDS.search(value):
        return None
    return {"operation": operation, **previous, field: value}


def parse(text, rooms, pending=None):
    """Return a reply, a clarification, or a proposed change without side effects."""
    if len(text) > 512 or any(unicodedata.category(char).startswith("C")
                              or char in "\u2028\u2029" for char in text):
        return _message(_HELP)
    phrase = _key(text).rstrip(".!…").rstrip()
    if _CANCEL.fullmatch(phrase.rstrip("?")):
        return _message("Modifica annullata.")
    if _LIST.fullmatch(phrase.rstrip("?").rstrip()):
        return _configuration(rooms)
    if phrase.rstrip("?").rstrip() in {"aiuto", "come funziona"}:
        return _message(_HELP)
    request = _request(phrase) or _continuation(phrase, pending)
    if not request or any(value and (not safe_alias(value) or _EXTRA_CONTROL_WORDS.search(value))
                          for key, value in request.items() if key in _FIELDS):
        return _message(_HELP)
    return _resolve(request, rooms)

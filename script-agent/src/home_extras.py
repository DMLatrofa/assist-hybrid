"""Local routes for exposed room sensors, shopping and the kitchen LED."""
from script_bindings import BINDINGS, SECOND

import asyncio
import re
import unicodedata
from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal

import aiohttp

import status_queries

from hass_api import HomeAssistantError, ServiceDispatchError

LED_ENTITY = BINDINGS["kitchen_led"]
SHOPPING_ENTITY = "todo.lista_della_spesa"


@dataclass(frozen=True)
class SensorRoute:
    area: str
    where: str
    where_en: str
    device_class: str


_ROOMS = (
    ("studio", BINDINGS["office_sensor"], "nello Studio", "in the study", ("studio", "study", "office")),
    (SECOND.replace(" ", "_"), BINDINGS["second_sensor"], "nello " + SECOND.title(), "in the second study",
     (SECOND, "secondo studio", "second study", "second office")),
    ("soggiorno", "termometro_salone", "in soggiorno", "in the living room",
     ("soggiorno", "salone", "sala", "living room")),
    ("bagno", "termometro_bagno", "in bagno", "in the bathroom", ("bagno", "bathroom")),
    ("camera_da_letto", "termostato_camera_da_letto", "in camera da letto", "in the bedroom",
     ("camera", "camera da letto", "bedroom")),
)
_SENSORS = {}
_ROOM_SENSOR = {}
for _area, _device, _where, _where_en, _names in _ROOMS:
    for _measure in ("temperature", "humidity"):
        _target = f"sensor.{_device}_{_measure}"
        _SENSORS[_target] = SensorRoute(_area, _where, _where_en, _measure)
        _ROOM_SENSOR[_measure, _area] = _target

_LIST = r"lista (?:della |di )?spesa"
_LIST_MENTION = re.compile(
    rf"\b(?:{_LIST}|lista per la spesa|elenco della spesa|shopping list|grocery list)\b"
)
_ROOM_LINK = {
    "it": re.compile(r"^(?:(?:in|a|di) (?:(?:il|lo|la) |l')?|"
                     r"(?:nel|nello|nella|al|allo|alla|del|dello|della) |(?:nell|all|dell)')"),
    "en": re.compile(r"^(?:(?:in|on|at|of|from) )?(?:the )?"),
}
_ROOM_CLAUSES = re.compile(
    r"[,;:.!?]|\b(?:and|or|but|then|before|after|when|while|if|unless|"
    r"e|ed|o|oppure|ma|poi|quindi|prima|dopo|quando|mentre|se)\b"
)
_TIME_INTRO = (
    r"(?:(?:ora|adesso|scusa|ehi),? )?"
    r"(?:(?:mi dici|mi sai dire|puoi dirmi|sapresti dirmi|dimmi|sai|vorrei sapere) )?"
)
_ASK_TIME = r"(?:che ore sono|che ora (?:e'|[eèé]))"
_CLOCK = re.compile(
    rf"{_TIME_INTRO}(?:{_ASK_TIME}|"
    r"(?:qual[ '][eèé] )?l'ora(?: (?:esatta|attuale))?|"
    r"(?:qual[ '][eèé] )?l'orario (?:esatto|attuale))"
    r"(?:,? (?:ora|adesso|in questo momento|a casa))?"
)
# The recognizer sometimes drops "è" before "oggi" or hears the link as "a".
_DATE_END = r"(?:(?:e'|[eèé]|abbiamo|siamo)(?: oggi)?|oggi)"
_ASK_DATE = rf"che (?:giorno|data) {_DATE_END}"
_DATE_AND_TIME = re.compile(
    rf"{_TIME_INTRO}(?:{_ASK_DATE},? [ea] {_ASK_TIME}|{_ASK_TIME},? [ea] {_ASK_DATE}|"
    r"(?:qual[ '][eèé] )?(?:la )?data(?: di oggi)? (?:e|ed) (?:l')?ora)"
)
_DATE = re.compile(
    rf"{_TIME_INTRO}(?:oggi,? )?(?:{_ASK_DATE}|(?:quanti ne abbiamo|a che giorno siamo)(?: oggi)?|"
    r"(?:qual[ '][eèé] )?il giorno di oggi|"
    r"(?:qual[ '][eèé] )?(?:la )?data(?: di oggi| odierna)?"
    r"(?: e (?:il )?giorno della settimana)?|"
    r"(?:il )?giorno della settimana e (?:la )?data(?: di oggi)?)"
)
_WEEKDAY = re.compile(
    rf"{_TIME_INTRO}(?:oggi,? )?(?:(?:in )?che giorno della settimana {_DATE_END}|"
    r"che giorno (?:e'|[eèé])(?: oggi)? della settimana|"
    r"(?:qual[ '][eèé] )?(?:il )?giorno della settimana(?: di oggi)?|"
    r"[eèé] che giorno della settimana)"
)
_CLOCK_QUESTIONS = {"clock": _CLOCK, "date": _DATE, "weekday": _WEEKDAY, "date_time": _DATE_AND_TIME}
_WEEKDAYS = ("lunedì", "martedì", "mercoledì", "giovedì", "venerdì", "sabato", "domenica")
_MONTHS = ("gennaio", "febbraio", "marzo", "aprile", "maggio", "giugno",
           "luglio", "agosto", "settembre", "ottobre", "novembre", "dicembre")
_ITALIAN_VALUE = r"(?:(?:qual [eè]|quant'[eè]|quanto [eè]|a quanto (?:sta|[eè])) )?"
_ENGLISH_VALUE = r"(?:(?:what is|what's) )?(?:the )?"
_SENSOR_QUESTIONS = {
    "it": {
        "temperature": (
            r"quanti gradi(?: (?:ci sono|fa)(?: (?:adesso|ora))?)?|"
            r"che temperatura(?: c'[eè]| fa)?|"
            rf"{_ITALIAN_VALUE}(?:la )?temperatura"
        ),
        "humidity": rf"che umidit[àa](?: c'[eè])?|{_ITALIAN_VALUE}(?:l')?umidit[àa]",
    },
    "en": {
        "temperature": rf"{_ENGLISH_VALUE}temperature|how (?:warm|hot|cold) is it",
        "humidity": rf"{_ENGLISH_VALUE}humidity|how humid is it",
    },
}
_LED = re.compile(
    r"(?:(?P<direct>accendi|spegni)|"
    r"mi (?P<polite>accendi|spegni)|puoi (?P<infinitive>accendere|spegnere)) "
    r"(?:(?:il|i) )?led (?:(?:della|in) )?cucina"
)
_LIST_READ = re.compile(
    rf"(?:la {_LIST}|{_LIST}|(?:leggi|mostra|mostrami|leggimi|mi leggi|mi mostri) (?:la )?{_LIST}|"
    rf"(?:(?:dimmi|mi dici) )?(?:(?:che |cosa |che cosa )c'è|quali sono le voci) nella {_LIST})"
)
_ADD = (
    re.compile(rf"(?:aggiungi|mi aggiungi|puoi aggiungere|metti|inserisci) (?P<item>.+) (?:alla|nella) {_LIST}", re.I),
    re.compile(rf"(?:aggiungi|mi aggiungi|puoi aggiungere|metti|inserisci) (?:alla|nella) {_LIST} (?P<item>.+)", re.I),
)
_COMPLETE = (
    re.compile(rf"(?:spunta|mi spunti|puoi spuntare) (?P<item>.+) (?:nella|dalla|sulla) {_LIST}", re.I),
    re.compile(rf"(?:segna|mi segni|puoi segnare) (?P<item>.+) come "
               rf"(?:completat[oa]|comprat[oa]|acquistat[oa]|fatt[oa]) (?:nella|sulla) {_LIST}", re.I),
    re.compile(rf"(?:segna|marca) come (?:completat[oa]|comprat[oa]|acquistat[oa]|fatt[oa]) "
               rf"(?P<item>.+) (?:nella|sulla) {_LIST}", re.I),
)
_ARTICLE = re.compile(r"^(?:(?:il|lo|la|i|gli|le) |l')(?=\S)", re.I)
_ITEM_WORD = r"[^\W_]+(?:['-][^\W_]+)*"
_ITEM = re.compile(rf"{_ITEM_WORD}(?: {_ITEM_WORD})*")
_ITEM_UNCERTAINTY = re.compile(
    r"\b(?:e|ed|o|oppure|anche|invece|poi|quindi|se|quando|dopo|non|mai|forse|anzi|per favore|"
    r"accendi|spegni|imposta|regola|porta|attiva|disattiva|apri|chiudi|annulla|cancella|"
    r"aggiungi|inserisci|rimuovi|elimina|spunta|segna|metti|leggi|mostra|dimmi|puoi|"
    r"turn|open|close|start|stop)\b"
)
_NUMERIC = re.compile(r"-?[0-9]{1,14}(?:\.[0-9]{1,14})?")
_SENSOR_UNITS = {"°C": "gradi", "°F": "gradi Fahrenheit", "%": "per cento"}
_HOME_ERRORS = (HomeAssistantError, aiohttp.ClientError, OSError, TypeError, ValueError, KeyError)


@dataclass(frozen=True)
class HomeExtra:
    kind: str
    target: str
    value: str = ""


@dataclass(frozen=True)
class HomeExtraResult:
    text: str
    issue: str = ""
    accepted: bool = False
    listed: tuple = ()


def _clean(text):
    return " ".join(unicodedata.normalize("NFC", text).replace("’", "'").split())


def _valid_item(item):
    phrase = item.casefold()
    return (len(item) <= 120 and _ITEM.fullmatch(item)
            and not _ITEM_UNCERTAINTY.search(phrase) and not _LIST_MENTION.search(phrase))


def _item_name(text):
    item = _ARTICLE.sub("", text)
    return item if _valid_item(item) else None


def _sensor_target(state, measure, name):
    if not name:
        return None
    candidates = {area for area, _, _, _, names in _ROOMS if name in names}
    info = getattr(state, "hass_info", None)
    aliases = getattr(getattr(state, "overrides", None), "names", None)
    for area, known in getattr(info, "areas", {}).items():
        names = aliases.names_for("area", area, known.names) if aliases else known.names
        if any(name == _clean(alias).casefold() for alias in names):
            candidates.add(area)
    if len(candidates) != 1:
        return None
    return _ROOM_SENSOR.get((measure, candidates.pop()))


def _sensor_question(text, lang, state):
    body = status_queries.read_question_body(text, lang)
    for measure, pattern in _SENSOR_QUESTIONS.get(lang, {}).items():
        match = re.fullmatch(rf"(?:{pattern})(?: (?P<room>.+))?", body)
        if not match:
            continue
        room = match["room"] or ""
        if _ROOM_CLAUSES.search(room):
            return None
        name = _ROOM_LINK[lang].sub("", room)
        target = _sensor_target(state, measure, name)
        return HomeExtra("sensor" if target else "unsupported", target or "", "en" if lang == "en" else "")
    return None


def recognize_home_extra(text, language, state=None):
    """Recognize a complete command and reserve shopping turns for local handling."""
    clean = _clean(text)
    phrase = clean.casefold()
    lang = (language or "").lower().replace("_", "-").split("-")[0]
    status = status_queries.question(phrase, lang)
    if status:
        return HomeExtra("status", "", f"{lang}/{status}")
    privacy_text = "".join(char for char in phrase if unicodedata.category(char) != "Cf")
    shopping = bool(_LIST_MENTION.search(re.sub(r"[^\w]+", " ", privacy_text)))
    if any(unicodedata.category(char).startswith("C") and char != "\t" for char in text):
        return HomeExtra("unsupported", SHOPPING_ENTITY) if shopping else None
    if lang != "it":
        return HomeExtra("unsupported", SHOPPING_ENTITY) if shopping else _sensor_question(phrase, lang, state)
    body = re.sub(r"^per favore,? |,? per favore(?=[.!?]?$)", "", clean, flags=re.I)
    question = body.endswith("?")
    body = re.sub(r"[.!?]$", "", body)
    phrase = body.casefold()

    if shopping:
        if _LIST_READ.fullmatch(phrase):
            return HomeExtra("shopping_list", SHOPPING_ENTITY)
        for kind, patterns in (("shopping_add", _ADD), ("shopping_complete", _COMPLETE)):
            for pattern in patterns:
                match = pattern.fullmatch(body)
                item = _item_name(match["item"]) if match else None
                if item:
                    return HomeExtra(kind, SHOPPING_ENTITY, item)
        return HomeExtra("unsupported", SHOPPING_ENTITY)

    for kind, pattern in _CLOCK_QUESTIONS.items():
        if pattern.fullmatch(phrase):
            return HomeExtra(kind, "")

    led = _LED.fullmatch(phrase)
    if led and (not question or not led["direct"]):
        verb = led["direct"] or led["polite"] or led["infinitive"]
        return HomeExtra("led", LED_ENTITY, "on" if verb.startswith("accend") else "off")

    return _sensor_question(phrase, lang, state)


def home_extra_exposed(state, request):
    """Admit only pinned IDs, using the existing Assist snapshot for topology."""
    info = getattr(state, "hass_info", None)
    if info is None:
        return False
    entity = info.entities.get(request.target)
    if not entity or entity.entity_id != request.target:
        return False
    if request.kind == "sensor":
        sensor = _SENSORS.get(request.target)
        return bool(sensor and entity.area_id == sensor.area and sensor.area in info.areas)
    if request.kind == "led":
        names = (*entity.names, entity.attributes.get("friendly_name"),
                 info.device_names.get(entity.device_id))
        return (request.target == LED_ENTITY and request.value in {"on", "off"}
                and entity.area_id == "cucina" and "cucina" in info.areas
                and entity.platform != "group" and "entity_id" not in entity.attributes
                and any(isinstance(name, str) and _clean(name).casefold() == "led cucina" for name in names))
    if request.target != SHOPPING_ENTITY:
        return False
    if request.kind == "shopping_list":
        return True
    return request.kind in {"shopping_add", "shopping_complete"} and _valid_item(request.value)


async def home_extra_current_exposure(hass, target):
    """Check that the pinned entity remains exposed to Assist."""
    if target not in _SENSORS and target not in {LED_ENTITY, SHOPPING_ENTITY}:
        return False
    async with asyncio.timeout(4):
        result = await hass._registry_command({"type": "homeassistant/expose_entity/list"})
    if not isinstance(result, dict) or not isinstance(result.get("exposed_entities"), dict):
        raise HomeAssistantError("Invalid Assist exposure response")
    exposure = result["exposed_entities"].get(target)
    return isinstance(exposure, dict) and exposure.get("conversation") is True


async def _current_state(hass, target):
    async with asyncio.timeout(4):
        snapshot = await hass._registry_command({"type": "get_states"})
    if not isinstance(snapshot, list):
        raise HomeAssistantError("Invalid state response")
    return next((row for row in snapshot if isinstance(row, dict) and row.get("entity_id") == target), {})


def _led_state(row):
    attrs = row.get("attributes")
    if isinstance(attrs, dict) and "entity_id" not in attrs and row.get("state") in ("on", "off"):
        return row["state"]
    return None


async def _led_confirmed(hass, expected):
    try:
        async with asyncio.timeout(1.25):
            for delay in (0, 0.2):
                if delay:
                    await asyncio.sleep(delay)
                if _led_state(await _current_state(hass, LED_ENTITY)) == expected:
                    return True
    except _HOME_ERRORS:
        return False
    return False


def _measurement(row, sensor, lang):
    attrs = row.get("attributes")
    value = row.get("state")
    if (not isinstance(attrs, dict) or attrs.get("device_class") != sensor.device_class
            or not isinstance(value, str) or not _NUMERIC.fullmatch(value)):
        return None
    number = Decimal(value)
    unit = attrs.get("unit_of_measurement")
    if sensor.device_class == "humidity":
        if unit != "%" or not 0 <= number <= 100:
            return None
        label = "L’umidità"
    else:
        if unit not in ("°C", "°F"):
            return None
        label = "La temperatura"
    value = format(number.normalize() if number else Decimal(0), "f")
    if lang == "en":
        units = {"°C": "degrees Celsius", "°F": "degrees Fahrenheit", "%": "percent"}
        return f"The {sensor.device_class} {sensor.where_en} is {value} {units[unit]}."
    return f"{label} {sensor.where} è {value.replace('.', ',')} {_SENSOR_UNITS[unit]}."


async def _pending_items(hass, entity=SHOPPING_ENTITY):
    result = await hass.call_service(
        "todo", "get_items", service_data={"status": ["needs_action"]},
        target={"entity_id": entity}, return_response=True, timeout=4,
    )
    response = result.get(entity) if isinstance(result, dict) else None
    items = response.get("items") if isinstance(response, dict) else None
    if not isinstance(items, list):
        raise HomeAssistantError("Invalid shopping list response")
    pending = {}
    seen = set()
    for item in items:
        if not isinstance(item, dict):
            raise HomeAssistantError("Invalid shopping list item")
        uid, summary, status = item.get("uid"), item.get("summary"), item.get("status")
        if (not isinstance(uid, str) or not uid or uid in seen or not isinstance(summary, str)
                or not summary.strip() or status not in ("needs_action", "completed")):
            raise HomeAssistantError("Invalid shopping list item")
        seen.add(uid)
        if status == "needs_action":
            pending[uid] = summary
    return pending


def _spoken_summary(summary):
    return _clean("".join(c for c in summary if not unicodedata.category(c).startswith("C")))


def _failure(request, issue):
    if request.target == SHOPPING_ENTITY:
        text = ("Non posso confermare la modifica alla lista della spesa."
                if request.kind in {"shopping_add", "shopping_complete"}
                else "Non sono riuscito a leggere la lista della spesa.")
    elif request.target == LED_ENTITY:
        text = "Non posso confermare il comando per il LED cucina."
    else:
        text = ("The requested sensor is unavailable." if request.value == "en"
                else "Il sensore richiesto non è disponibile.")
    return HomeExtraResult(text, issue)


def _spoken_time(stamp: datetime) -> str:
    hour = {0: "È mezzanotte", 1: "È l’una", 12: "È mezzogiorno"}.get(
        stamp.hour, f"Sono le {stamp.hour}")
    if not stamp.minute:
        return hour + "."
    minutes = "un minuto" if stamp.minute == 1 else f"{stamp.minute} minuti"
    return f"{hour} e {minutes}."


def agreed_clock_question(readings, language):
    """Accept only two complete questions asking for the same public clock information."""
    first, second = readings
    request = recognize_home_extra(first, language)
    if request and request.kind in _CLOCK_QUESTIONS and request == recognize_home_extra(second, language):
        return request
    return None


def _spoken_calendar(stamp: datetime, kind: str) -> str:
    """Keep the date in HA's zone and use Italian names regardless of system locale."""
    if kind == "clock":
        return _spoken_time(stamp)
    weekday = _WEEKDAYS[stamp.weekday()]
    if kind == "weekday":
        return f"Oggi è {weekday}."
    day = "primo" if stamp.day == 1 else str(stamp.day)
    date = f"Oggi è {weekday} {day} {_MONTHS[stamp.month - 1]} {stamp.year}."
    return date + " " + _spoken_time(stamp) if kind == "date_time" else date


async def execute_home_extra(state, request, *, dry_run=False, can_send=None):
    """Run a local request once, with no writes or private reads during simulation."""
    if request.kind == "status":
        lang, kind = request.value.split("/")
        if dry_run:
            return HomeExtraResult("Status check preview." if lang == "en" else "Simulazione della lettura degli stati.")
        try:
            report = await status_queries.read_status(state, kind, lang, LED_ENTITY)
            return HomeExtraResult(report.text, listed=report.items)
        except _HOME_ERRORS:
            return HomeExtraResult("I can't check the devices right now." if lang == "en" else
                                   "Non riesco a leggere gli stati in questo momento.", "status-unavailable")
    if request.kind in _CLOCK_QUESTIONS:
        # A fixed template reads only the clock. The tester can use the same path.
        try:
            stamp = await state.hass.get_local_time()
            return HomeExtraResult(_spoken_calendar(stamp, request.kind))
        except _HOME_ERRORS:
            what = "l’ora" if request.kind == "clock" else "la data"
            return HomeExtraResult(f"Non riesco a leggere {what} di Home Assistant.", "clock-unavailable")
    if request.kind == "unsupported":
        if request.target == SHOPPING_ENTITY:
            text = "Dimmi se vuoi leggere la lista della spesa, aggiungere una voce o spuntarne una."
        elif request.value == "en":
            text = "Which room should I check for temperature or humidity?"
        else:
            text = "Per quale stanza vuoi leggere la temperatura o l’umidità?"
        return HomeExtraResult(text, "unsupported-home-extra")
    if not home_extra_exposed(state, request):
        return _failure(request, "target-unavailable")
    if dry_run:
        previews = {
            "sensor": ("Sensor reading preview." if request.value == "en"
                       else "Simulazione della lettura del sensore."),
            "led": "Simulazione del comando per il LED cucina.",
            "shopping_list": "Simulazione della lettura della lista della spesa.",
            "shopping_add": "Simulazione dell’aggiunta alla lista della spesa.",
            "shopping_complete": "Simulazione del completamento di una voce della lista della spesa.",
        }
        return HomeExtraResult(previews[request.kind])

    hass = state.hass
    target = {"entity_id": request.target}
    try:
        if not await home_extra_current_exposure(hass, request.target):
            return _failure(request, "target-unavailable")
        row = await _current_state(hass, request.target)
        if row.get("state") in (None, "unknown", "unavailable"):
            return _failure(request, "target-unavailable")
        if request.kind == "sensor":
            text = _measurement(row, _SENSORS[request.target], request.value)
            return HomeExtraResult(text) if text else _failure(request, "target-unavailable")
        if request.kind == "led":
            if _led_state(row) is None:
                return _failure(request, "target-unavailable")
            await hass.call_service(
                "switch", f"turn_{request.value}", target=target, timeout=4, can_send=can_send,
            )
            if not await _led_confirmed(hass, request.value):
                return HomeExtraResult("Comando per il LED cucina accettato da Home Assistant.", accepted=True)
            state_word = "acceso" if request.value == "on" else "spento"
            return HomeExtraResult(f"LED cucina {state_word}.")
        if request.kind == "shopping_add":
            await hass.call_service(
                "todo", "add_item", service_data={"item": request.value}, target=target,
                timeout=4, can_send=can_send,
            )
            return HomeExtraResult(f"Ho aggiunto {request.value} alla lista della spesa.")

        items = await _pending_items(hass)
        if request.kind == "shopping_list":
            summaries = [label for item in items.values() if (label := _spoken_summary(item))]
            if items and not summaries:
                return _failure(request, "service-error")
            text = ("Voci ancora da spuntare nella lista della spesa. " + ", ".join(summaries) + "."
                    if summaries else "La lista della spesa è vuota.")
            return HomeExtraResult(text)

        item = request.value.casefold()
        matches = [uid for uid, summary in items.items() if _clean(summary).casefold() == item]
        if not matches:
            return HomeExtraResult("Non trovo questa voce tra quelle ancora da spuntare.", "shopping-item-not-found")
        if len(matches) != 1:
            return HomeExtraResult("Ci sono più voci con questo nome nella lista.", "shopping-item-ambiguous")
        await hass.call_service(
            "todo", "update_item", service_data={"item": matches[0], "status": "completed"},
            target=target, timeout=4, can_send=can_send,
        )
        return HomeExtraResult(f"Ho spuntato {request.value} dalla lista della spesa.")
    except ServiceDispatchError as error:
        return _failure(request, error.issue)
    except _HOME_ERRORS:
        return _failure(request, "service-error")

"""Check that each proposed catalog action is supported by the spoken request."""

from collections import defaultdict
from dataclasses import dataclass, field
import re
import unicodedata

from action_validation import _NUMBERS
from catalog_phrasing import frame
from request_phrasing import light_heat_pair


def _words(pattern):
    return re.compile(r"(?<!\w)(?:" + pattern + r")(?!\w)")


_UNSAFE = _words(
    r"non|no|mai|forse|magari|probabilmente|eventualmente|se|qualora|quando|finche|finché|"
    r"mentre|dopo|prima che|a meno che|oppure|o|o magari|anz[iì]|annull\w*|lascia(?:re)? stare|"
    r"evita\w*|tranne|eccetto|senza|domani|stasera|pi[uù] tardi|in seguito|"
    r"not|never|unless|without|maybe|perhaps|probably|except|or|if|when|whenever|while|after|"
    r"later|instead|actually|cancel\w*|forget (?:it|that)|leave .+ alone|hold off|"
    r"tomorrow|tonight|schedule|every|would happen|what about|rather than|"
    r"don't|doesn't|shouldn't|wouldn't|can't|couldn't|won't|"
    r"all(?!')|tutt[oiae]|entrambe|entrambi|both"
)
_ON = _words(
    r"(?:ri)?accend(?:i|ere|ila|ilo|ile|ili|iamo)|attiv(?:a|i|are|ala|alo)|"
    r"avvi(?:a|i|are)|illumin(?:a|i|are)|acces[oaie]|"
    r"fa(?:i|mmi|re) partire|(?:mi )?fa(?:i|mmi|re) (?:un po'? di )?luce|"
    r"on|start|activate|enable|light up|give (?:me|us) (?:(?:a bit of|some) )?light|"
    r"(?:i|we) (?:could use|need|would like) (?:a bit of|some) light|"
    r"vorrei (?:un po'? di )?luce"
)
_OFF = _words(
    r"spegni(?:la|lo|li|le)?|spegnere|disattiv(?:a|i|are|ala|alo)|"
    r"ferma(?:re)?|spent[oaie]|togli(?:ere)? (?:la )?luce|"
    r"off|stop|deactivate|disable|extinguish|turn out|put out"
)
_SET = _words(
    r"impost(?:a|i|are|ala|alo)|mett(?:i|ere|ila|ilo)|port(?:a|i|are|ala|alo)|regol(?:a|i|are|ala|alo)|"
    r"abbass(?:a|i|are|ala|alo)|alz(?:a|i|are|ala|alo)|aument(?:a|i|are)|riduc(?:i|e|ere)|"
    r"set|adjust|change|dim|brighten|raise|lower|bring|make"
)
_RUN = _words(r"esegu(?:i|ire|imi)|lanci(?:a|are)|run|launch")
_RELATIVE = _words(r"abbass\w*|alz\w*|aument\w*|riduc\w*|dim|brighten|raise|lower|bring|by")
_READ = _words(
    r"dimmi|dirmi|dic[io]|dire|controll\w*|verific\w*|leggi|leggimi|elenc\w*|mostr\w*|"
    r"indicami|quant[oiae]|qual[ei]|che temperatura|che umidit[aà]|che valore|(?:posso|vorrei) sapere|"
    r"tell|check|read|report|list|show|what(?:'s)?|which|how (?:warm|hot|cold|humid|many)|"
    r"(?:is|are) (?:the|there|any)|(?:does|do) (?:the|any)"
)
_STATUS = _words(r"quali|quante|elenc\w*|list|which|how many")
_HEATING_STATUS = _words(r"scald\w*|in funzione|in uso|are (?:still )?heating|active|running|enabled")
_REQUEST = _words(
    r"(?:can|could|would|will) you(?: mind)?|do you mind|puoi|potresti|potete|"
    r"ci(?= (?:accendi|spegni)\b)|accendiamo|"
    r"saresti cos[iì] gentile da|ti dispiac(?:e|erebbe)(?: di)?|"
    r"mi(?= (?:riaccendi|accendi|spegni|attivi|disattivi|fai|imposti|metti|regoli|porti|abbassi|alzi)\b)|"
    r"please|per favore|per piacere|i(?:'d| would) like|vorrei"
)
_STATE = _words(r"is|are|was|were|sono|era|erano|risulta|è|stato|stata|sta|stanno|rimane|rimangono|resta|restano")
_SELF_MODAL = _words(r"(?:can|could|would|should|may|might|must|do) (?:i|we)|"
                     r"(?:i|we) (?:can|could|should|may|might|must|will|shall)(?! use\b)|"
                     r"(?:i|we) (?:need|want|have|plan|intend|like) to|"
                     r"(?:i|we) would (?!like\b)\w+|posso|potrei")
_POSITION = _words(r"on (?:the|my|your) (?:right|left|wall|ceiling|desk|floor|table|shelf)")
_NOW = _words(r"right now")
_LED = _words(r"leds?")
_LED_ALIAS = re.compile(r"(?:leds? (?P<after>.+)|(?P<before>.+) leds?)$")
_LED_LOCATION = ("in ", "in the ", "di ", "del ", "della ", "dello ", "nel ", "nella ", "nello ")
_SCRIPT_START = _words(r"start|avvi(?:a|i|are)")
_PLURAL_DEVICE = _words(r"fans|extractors|vents|ventole|aspiratori|ventilatori|"
                        r"radiators|heaters|thermostats|termosifoni|radiatori|termostati|valvole")
_LIGHT_NOUN = _words(r"luc[ei]|lampad[ae]|lampadin[ae]|light(?:s|ing)?|lamps?|bulbs?|leds?")
_TURN = _words(r"turn(?:ing)?|switch(?:ing)?|put(?:ting)?")
_LOCATIVE = re.compile(r"^\s*(?:in|nel|nello|nella|dentro|at|inside)\b")
_HERE = _words(r"lì|là|in quella stanza|nella stessa stanza|nello stesso locale|in there|out there|in the same room|there too")
_CLITIC = _words(r"(?:accendi|spegni)l([oa])")
_NOUN_LINK = _words(r"il|lo|la|le|i|gli|l|in|nel|nello|nella|del|della|dello|the|of")
_SPLIT = re.compile(
    r"(?P<sentence>\?|[;!]|(?<!\d)\.|\.(?!\d)|…)|"
    r"(?P<sequence>\b(?:e poi|e quindi|e infine|poi|quindi|infine|and then|and finally|then|finally)\b)|"
    r"(?P<soft>(?<!\d),|,(?!\d)|\b(?:and(?! a half\b)|e(?! mezzo\b)|ed)\b)"
)
_BEFORE = _words(r"prima di|before")
_BACKGROUND = re.compile(
    r"(?:ho finit[oa] di \w+(?: (?:il|la|lo|i|le) \w+)?|"
    r"(?:ho pers[oa]|stanno arrivando|sono arrivat[ei]) (?:\w+ )?\w+|"
    r"i(?:'m| am) done \w+ing(?: (?:the|my|a) \w+)?|"
    r"i(?:'ve| have) lost (?:\w+ )?\w+|(?:the )?\w+ (?:are|is) arriving|"
    r"(?:it(?:'s| is)(?: getting)? (?:too |very )?(?:dark|cold|hot)|"
    r"(?:è|fa|c'è) (?:troppo |molto )?(?:buio|freddo|caldo)))"
)
_DOMAINS = {
    "light": _words(r"luc[ei]|lampad[ae]|lampadin[ae]|illuminazion[ei]|luminosit[aà]|"
                    r"intensit[aà]|light(?:s|ing)?|lamps?|bulbs?|brightness|leds?"),
    "heating": _words(r"riscaldamento|radiator[ei]|termostat[oi]|termosifon[ei]|valvol[ae]|"
                      r"heating|radiators?|thermostats?|heaters?|heat"),
    "fan": _words(r"aspirator[ei]|ventol[ae]|ventilator[ei]|(?:extractor )?fans?|extractor"),
    "temperature": _words(r"temperatur[ae]|termometr[oi]|temperature|thermometers?|"
                          r"quanti gradi|how (?:warm|hot|cold)"),
    "humidity": _words(r"umidit[aà]|humidity|humid|igrometr[oi]|hygrometers?"),
}
_FILLER = set("""
    a ad al allo alla ai agli alle da dal dalla dallo dai dagli dalle
    del della dello dei degli delle dell di in nel nella nello nei negli nelle
    sul sulla sullo sui sulle su un uno una il lo la i le gli li l
    mi me ci ce ti te si per piacere favore cortesia gentile gentilmente grazie anche pure
    vorrei voglio potrei puoi potresti potete
    ora adesso subito prima poi infine e ed che cosa c s proprio
    quello quella quelle quelli questa questo queste questi
    essere sono sta stanno stia sia era è rimaste rimasti rimasto rimasta
    ancora quanto quanti quanta quale quali stanza stanze locale locali
    to at for of the an it its up back again
    please thanks thank you can could would will i we d like want need us
    there any ones one room rooms is are be still were first now
    finally same your my our and that just a bit some color colour colore
""".split())
_EN_SMALL = dict(zip(
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen "
    "sixteen seventeen eighteen nineteen".split(), range(20)
))
_EN_NUMBERS = {
    **_EN_SMALL, "one hundred": 100, "a hundred": 100,
    **{f"{ten}{' ' + unit if value else ''}": decade + value
       for decade, ten in zip(range(20, 100, 10), "twenty thirty forty fifty sixty seventy eighty ninety".split())
       for unit, value in _EN_SMALL.items() if value < 10},
}
_NUMBERS_BY_WORD = {**_NUMBERS, **_EN_NUMBERS}
_NUMERAL = r"\d+(?:[.,]\d+)?|" + "|".join(sorted(_NUMBERS_BY_WORD, key=len, reverse=True))
_AMOUNT = re.compile(
    r"(?<![\w+\-~≈±.,−])(?P<number>" + _NUMERAL + r")\s*"
    r"(?P<unit>%|per ?cento\b|percent(?:age)?\b|"
    r"(?:and a half )?degrees?\b(?: celsius\b)?|gradi\b(?: e mezzo\b| celsius\b)?|°\s*c\b)"
)
_DEGREE_READ = _words(r"quanti gradi|how (?:warm|hot|cold)")
_ABSOLUTE = re.compile(r"\b(?:a|al|alla|all'|at|to|su)\s*$")
_ELIDED_ARTICLE = re.compile(r"\ball'$")
_BRIGHTNESS = {
    100: _words(r"al massimo|massima (?:luminosit[aà]|intensit[aà])|full brightness|maximum brightness"),
    50: _words(r"a met[aà] (?:luminosit[aà]|intensit[aà])|half brightness"),
    25: _words(r"a un quarto(?: (?:di )?(?:luminosit[aà]|intensit[aà]))?|quarter brightness"),
}
_COLORS = {
    "cool_white": r"cool white|cold white|bianc[oa] fredd[oa]",
    "neutral_white": r"neutral white|bianc[oa] neutr[oa]",
    "warm_white": r"warm white|bianc[oa] cald[oa]|white|bianc[oa]",
    "red": r"red|ross[oa]",
    "blue": r"blue|blu",
    "green": r"green|verd[ei]",
    "yellow": r"yellow|giall[oa]",
    "magenta": r"magenta|fuchsia|fucsia",
    "pink": r"pink|rosa",
    "purple": r"purple|violet|viola|violett[oa]",
    "orange": r"orange|arancion[ei]|arancio",
    "lime": r"lime",
    "turquoise": r"turquoise|turchese",
    "cyan": r"cyan|ciano",
    "sky_blue": r"sky blue|azzurr[oa]|celeste",
    "indigo": r"indigo|indaco",
    "lilac": r"lilac|lilla",
}
# The fallback white alternatives must follow the explicitly qualified shades.
_COLOR = _words("|".join(f"(?P<{key}>{value})" for key, value in _COLORS.items()))


def _normalize(text):
    text = unicodedata.normalize("NFKC", text).casefold().replace("’", "'")
    text = re.sub(r"(?<=[a-z])-(?=[a-z])", " ", text)
    return " ".join(text.split())


def _catalog_names(rows):
    names = defaultdict(list)
    for row in rows:
        labels = set(map(_normalize, row["names"]))
        if row["kind"] == "light":
            for label in tuple(labels):
                led = _LED_ALIAS.fullmatch(label)
                if not led:
                    continue
                place = led["after"] or led["before"]
                if not place.startswith(_LED_LOCATION):
                    labels.update(prefix + location + place for prefix in ("led ", "leds ")
                                  for location in _LED_LOCATION)
        for label in labels - {""}:
            names[label].append(row)
    if not names:
        return names, re.compile(r"(?!)")
    return names, _words("|".join(map(re.escape, sorted(names, key=len, reverse=True))))


def _intent_cues(body):
    return any(pattern.search(body) for pattern in (_ON, _OFF, _SET, _RUN, _READ, _COLOR, _AMOUNT))


def _background(body):
    return bool(_BACKGROUND.fullmatch(body.strip()) and not _intent_cues(body))


def _clauses(text, names):
    """Split independent clauses while keeping room lists and compound values together."""
    output = []
    start = 0
    connector = None
    masked = names.sub(lambda match: " " * len(match[0]), text)
    for sep in _SPLIT.finditer(masked):
        left = text[start:sep.start()].strip(" ,")
        right = text[sep.end():]
        split = sep.lastgroup != "soft"
        if not split:
            following = _SPLIT.search(masked, sep.end())
            leg = masked[sep.end():following.start() if following else len(text)]
            left_masked = masked[start:sep.start()]
            split = (_background(left) or _background(right)
                     or (_intent_cues(left_masked) and (
                         any(pattern.search(leg) for pattern in (_ON, _OFF, _SET, _RUN, _READ))
                         or (_intent_cues(leg) and names.search(text[sep.end():sep.end() + len(leg)])))))
        if not split:
            continue
        if left:
            output.append((left, sep[0] == "?", connector))
        start = sep.end()
        if sep.lastgroup == "sentence":
            connector = "question" if sep[0] == "?" else "sentence"
        elif sep.lastgroup == "sequence":
            connector = "sequence"
        else:
            connector = "joined"
    tail = text[start:].strip(" ,")
    if tail:
        output.append((tail, False, connector))
    return output


def _segments(text, names):
    positions = list(_BEFORE.finditer(text))
    if not positions:
        return _clauses(text, names)
    if len(positions) != 1:
        return []
    mark = positions[0]
    if mark.start():
        head = _clauses(text[:mark.start()], names)
        tail = _clauses(text[mark.end():], names)
        return head + tail if head and tail else []
    # In a leading "before X, Y", the second clause is the first requested action.
    match = re.fullmatch(r"([^,]+),\s*(.+)", text[mark.end():].strip())
    if not match:
        return []
    first, second = (_clauses(text, names) for text in match.groups())
    return second + first if len(first) == len(second) == 1 else []


@dataclass
class _Evidence:
    kind: str
    op: str
    mentions: list
    links: list
    values: dict = field(default_factory=dict)
    locative: bool = False
    deictic: bool = False
    explicit_kind: bool = False
    polite: bool = False
    led: bool = False


def _quantities(body):
    values = {}
    spans = []
    for match in _AMOUNT.finditer(body):
        unit = match["unit"]
        key = "brightness" if re.match(r"%|per", unit) else "degrees"
        number = match["number"]
        value = _NUMBERS_BY_WORD.get(number)
        if value is None:
            value = float(number.replace(",", "."))
        if "half" in unit or "mezzo" in unit:
            if "." in number or "," in number:
                return None, None
            value += 0.5
        if key in values or (_RELATIVE.search(body) and not _ABSOLUTE.search(body[:match.start()])):
            return None, None
        values[key] = value
        article = _ELIDED_ARTICLE.search(body[:match.start()])
        spans.append((article.start() if article else match.start(), match.end()))
    for value, pattern in _BRIGHTNESS.items():
        for match in pattern.finditer(body):
            if "brightness" in values:
                return None, None
            values["brightness"] = value
            spans.append(match.span())
    for match in _COLOR.finditer(body):
        if "color" in values:
            return None, None
        values["color"] = match.lastgroup
        spans.append(match.span())
    return values, spans


def _blank(body, spans):
    for start, end in sorted(spans, reverse=True):
        body = body[:start] + " " * (end - start) + body[end:]
    return body


def _evidence(body, question, connector, previous, names, aliases):
    coordinated = connector == "question" and bool(re.match(r"^(?:and|e|ed)\s+", body))
    if coordinated:
        body = re.sub(r"^(?:and|e|ed)\s+", "", body)
    matches = list(aliases.finditer(body))
    mentions = [names[match[0]] for match in matches]
    links = [body[left.end():right.start()] for left, right in zip(matches, matches[1:])]
    target_surface = " ".join(match[0] for match in matches)
    residual = _blank(body, [match.span() for match in matches])
    properties, spans = _quantities(residual)
    if properties is None:
        return None
    rest = _blank(residual, spans)
    read = bool(_READ.search(rest))
    script_start = (len(mentions) == 1 and len(mentions[0]) == 1
                    and mentions[0][0]["kind"] == "script" and _SCRIPT_START.search(rest))
    on = bool(_ON.search(_SCRIPT_START.sub(" ", rest) if script_start else rest))
    off = bool(_OFF.search(rest))
    turn_out = re.search(r"\bturn (?:the )?[\w ]*(?:light|lamp) out\b", body)
    off = off or bool(turn_out)
    set_value = bool(_SET.search(rest))
    run = bool(_RUN.search(rest) or script_start)
    domains = {kind for kind, pattern in _DOMAINS.items() if pattern.search(rest + " " + target_surface)}
    if (domains == {"light"} and not properties and not off and not run
            and re.search(r"\bmetti (?:la )?luce\b", body)):
        set_value = False
        on = True
    clitic = _CLITIC.search(rest)
    if not domains and previous and connector == "sequence" and clitic:
        if previous.kind != {"a": "light", "o": "heating"}[clitic[1]]:
            return None
        domains.add(previous.kind)
    explicit_kind = bool(domains)
    polite = bool(_REQUEST.search(rest) or coordinated and previous and previous.polite)
    if not read and (_SELF_MODAL.search(rest) or _POSITION.search(body)):
        return None
    if read:
        sensor = domains & {"temperature", "humidity"}
        if len(sensor) == 1 and not (on or off or set_value or run or properties):
            kind = sensor.pop()
        elif _STATUS.search(rest) and not (properties or set_value or run or _TURN.search(rest)):
            if domains == {"light"} and (_ON.search(body) or _OFF.search(body)):
                if _OFF.search(body):
                    return None
                kind = "lights_on"
            elif domains == {"heating"} and (_ON.search(body) or _HEATING_STATUS.search(body)):
                if _OFF.search(body):
                    return None
                kind = "heating_on"
            elif (not domains and previous and previous.kind in {"light", "heating"}
                  and connector in {"sequence", "joined"} and _ON.search(body)):
                kind = "lights_on" if previous.kind == "light" else "heating_on"
            else:
                return None
        else:
            return None
        op = "read"
    elif run:
        if on or off or properties or set_value or not mentions or question and not polite:
            return None
        kind, op = "script", "run"
    else:
        if question and not polite:
            return None
        if _STATE.search(rest) or _HEATING_STATUS.search(rest) or on and off:
            return None
        if "degrees" in properties:
            if set(properties) != {"degrees"} or domains - {"heating", "temperature"} or on or off:
                return None
            kind, op = "heating", "set"
            explicit_kind = True
        elif properties:
            if domains - {"light"} or off:
                return None
            kind, op = "light", "set"
            explicit_kind = True
        elif on or off:
            if len(domains) > 1 or domains & {"temperature", "humidity"} or set_value:
                return None
            kind, op = next(iter(domains), "light"), "on" if on else "off"
        elif (previous and previous.op in {"on", "off"} and not previous.values
              and connector == "sequence" and len(domains) == 1
              and domains <= {"light", "heating", "fan"} and not set_value):
            # "Switch off the radiator, then the light." Carry only polarity.
            # Location still needs an explicit target or a scoped room.
            kind = next(iter(domains))
            if _NOUN_LINK.sub(" ", _DOMAINS[kind].sub(" ", rest)).strip(" ,.'"):
                return None
            op = previous.op
        elif previous and connector in {"sequence", "joined"} and mentions and _LOCATIVE.match(body):
            if set_value or domains - {previous.kind}:
                return None
            kind, op = previous.kind, previous.op
            properties = previous.values.copy()
        else:
            return None

    if op != "read" and kind in {"light", "heating", "fan"} and not _device_operands(body, matches, kind):
        return None
    residual = rest
    if turn_out and kind == "light":
        residual = _words("out").sub(" ", residual)
    if "degrees" in properties:
        residual = _words(r"keep|tieni|scegli").sub(" ", residual)
    if "brightness" in properties:
        residual = _words(r"con|with").sub(" ", residual)
    if read:
        residual = _words(r"valore|rileva|rilevi|segna|sensore|sensor|from|reading|showing").sub(" ", residual)
    for pattern in (_DEGREE_READ, _ON, _OFF, _READ, _REQUEST, _SET, _RUN, _TURN,
                    _HEATING_STATUS, _HERE, _NOW, *_DOMAINS.values()):
        residual = pattern.sub(" ", residual)
    if kind.endswith("_on"):
        residual = _words(r"have|their|risultano").sub(" ", residual)
    tokens = re.findall(r"\w+|[^\s,.'’\w]", residual)
    if set(tokens) - _FILLER or re.search(r"\b(?:and|e|ed)\s*$", body):
        return None
    if op != "read" and _STATUS.search(rest):
        return None
    if kind.endswith("_on") and any(all(row["kind"] != kind for row in mention) for mention in mentions):
        return None
    return _Evidence(kind, op, mentions, links, properties, bool(_LOCATIVE.match(body)),
                     bool(_HERE.search(rest)), explicit_kind, polite, kind == "light" and bool(_LED.search(body)))


def _area(row):
    return _normalize(row.get("area") or "")


_COORDINATED = re.compile(r",|\b(?:and|e|ed)\b")


def _device_operands(body, matches, kind):
    """Keep device nouns in coordinated operands from changing an earlier bare target."""
    noun = _LIGHT_NOUN if kind == "light" else _DOMAINS[kind]
    masked = _blank(body, [match.span() for match in matches])
    joins = [join for join in _COORDINATED.finditer(masked)
             if join[0] != "," or _intent_cues(masked[:join.start()])]
    if not joins:
        return True
    bounds = [(0, joins[0].start())]
    bounds.extend((join.end(), following.start()) for join, following in zip(joins, joins[1:]))
    bounds.append((joins[-1].end(), len(body)))
    seen_name = seen_noun = False
    for start, end in bounds:
        part = body[start:end]
        mention = next((match for match in matches if start <= match.start() < end
                        and not noun.fullmatch(match[0])), None)
        typed = noun.search(part)
        if typed and not mention:
            return False
        if typed and seen_name and not seen_noun and kind != "light":
            if not _PLURAL_DEVICE.search(part) or mention.start() - start > typed.start():
                return False
        seen_name |= mention is not None
        seen_noun |= typed is not None
    return True


def _is_led(row):
    return any(_LED.search(_normalize(name)) for name in row["names"])


def _one_area(rows):
    areas = {_area(row) for row in rows}
    return next(iter(areas)) if len(areas) == 1 else ""


def _explicit_targets(evidence):
    selected = []
    previous = None
    for index, mention in enumerate(evidence.mentions):
        matching = [row for row in mention if row["kind"] == evidence.kind
                    and (not evidence.led or _is_led(row))]
        if len(matching) != 1:
            return None
        row = matching[0]
        if previous is not None and not _COORDINATED.search(evidence.links[index - 1]):
            if row == previous:
                continue
            if (evidence.kind != "light" or not _area(previous) or _area(previous) != _area(row)
                    or {previous.get("primary"), row.get("primary")} != {True, False}):
                return None
            if previous.get("primary"):
                selected[-1] = row
                previous = row
            continue
        if row not in selected:
            selected.append(row)
        previous = row
    return selected


def _resolve(evidence, rows, selected, context, shared):
    if selected:
        return selected
    candidates = [row for row in rows if row["kind"] == evidence.kind and (not evidence.led or _is_led(row))]
    if evidence.kind.endswith("_on"):
        return candidates if len(candidates) == 1 else []
    area = context if evidence.deictic or evidence.explicit_kind else ""
    if not area and evidence.explicit_kind and evidence.kind in {"light", "heating", "fan"}:
        area = shared
    if area:
        candidates = [row for row in candidates if _area(row) == area]
        if evidence.kind == "light":
            candidates = [row for row in candidates if row.get("primary") is not False]
        return candidates if len(candidates) == 1 else []
    if evidence.kind == "fan" and evidence.explicit_kind and not evidence.deictic:
        return candidates if len(candidates) == 1 else []
    return []


def grounded(text: str, language: str, rows: list[dict], actions: list[dict]) -> bool:
    """Verify exact targets, operation, values, coverage and order for a validated proposal."""
    lang = language.lower().replace("_", "-").split("-")[0]
    if (lang not in {"it", "en"}
            or not text or not actions or any(unicodedata.category(char).startswith("C") for char in text)):
        return False
    names, aliases = _catalog_names(rows)
    request = frame(_normalize(text), names, aliases, _UNSAFE.search, _DOMAINS)
    if request is None:
        return False
    text = request.text
    if request.count is not None and len(actions) != request.count:
        return False
    if request.read_only and (len(actions) != 1 or actions[0].get("op") != "read"):
        return False
    if not text or re.search(r"\b(?:and|then|e|ed|poi|quindi|infine)[.,!?; ]*$", text):
        return False
    pair = light_heat_pair(text, lang)
    if pair:
        first, second, location, room = pair
        if room not in names:
            return False
        text = f"{first} {location} " + ("e " if lang == "it" else "and ") + second
    evidence = []
    for body, question, connector in _segments(text, aliases):
        if not question and not aliases.search(body) and _background(body):
            continue
        previous = evidence[-1][0] if evidence else None
        clause = _evidence(body, question, connector, previous, names, aliases)
        if clause is None:
            return False
        selected = _explicit_targets(clause)
        if selected is None:
            return False
        evidence.append((clause, selected, connector))

    expected = []
    seen = set()
    context = ""
    previous_area = ""
    for index, (clause, selected, connector) in enumerate(evidence):
        last = _one_area(selected)
        if connector == "sentence":
            context = ""
        if clause.locative and last:
            context = last
        shared = ""
        if index + 1 < len(evidence) and evidence[index + 1][2] == "joined":
            shared = _one_area(evidence[index + 1][1])
        if connector == "joined" and previous_area and not selected:
            if shared and shared != previous_area:
                return False
            shared = previous_area
        selected = _resolve(clause, rows, selected, previous_area if clause.deictic else context, shared)
        if not selected or (context and any(_area(row) != context for row in selected)
                            and not clause.kind.endswith("_on")):
            return False
        previous_area = _one_area(selected)
        for row in selected:
            if row["id"] in seen:
                return False
            seen.add(row["id"])
            expected.append((row, clause.op, clause.values))

    if pair and (len(expected) != 2 or not _one_area([row for row, _, _ in expected])
                 or {row["kind"] for row, _, _ in expected} != {"light", "heating"}
                 or any(row not in names[room] for row, _, _ in expected)):
        return False
    if len(expected) != len(actions):
        return False
    for (row, op, values), proposal in zip(expected, actions):
        ops = {"on", "set"} if row["kind"] == "light" and op == "set" else {op}
        supported = bool(ops.intersection(row["ops"]))
        if (proposal["id"] != row["id"] or proposal["op"] not in ops or not supported
                or {key: value for key, value in proposal.items() if key not in {"id", "op"}} != values):
            return False
    return True

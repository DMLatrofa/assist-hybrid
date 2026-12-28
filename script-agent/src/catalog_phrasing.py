"""Recognize request framing without using the provider's proposed actions.

Only a bounded declarative aside can be separated from an instruction. Room
references are carried across that boundary only when the text supplies one
unambiguous topic. The ordinary device and value checks still apply afterwards.
"""

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class Request:
    text: str
    count: int | None = None
    read_only: bool = False


def _words(source):
    return re.compile(r"(?<!\w)(?:" + source + r")(?!\w)")


# Quoting, asking for permission and reporting speech are not instructions.
# A word-internal apostrophe is common in both supported languages.
_REPORTED = re.compile(
    r"""["“”«»‘`]|(?<!\w)'|\b(?:would you like (?:me|us) to|do you want (?:me|us) to|"""
    r"should (?:i|we)|can you (?:say|repeat|translate)|ripeti|traduci|immagina|pretend|"
    r"quote|quoted|repeat|ignore|disregard|instead of|rather than|anzich[eé]|a meno che|"
    r"(?:i|we) (?:just |already )?(?:switched|turned)|"
    r"do you (?:know|think)|do i|you (?:said|asked)|whether|suppose|simula|esempio|example)\b"
)
_BOUNDARY = re.compile(r"[.!?](?:\s+|$)")
# These must never disappear with a contextual explanation. In particular,
# recognizing a room in arbitrary filler is insufficient to infer an action.
_CONFLICT = _words(
    r"poi|then|also|invece|oppure|anche|or|o|if|unless|se|when|quando|"
    r"all|tutt[eoia]|altro|altra|other|except|tranne|only|solo|without|senza|"
    r"please|per favore|puoi|potresti|you|turn\w*|switch\w*|start\w*|stop\w*|"
    r"open\w*|close\w*|unlock\w*|lock\w*|play\w*|set|change\w*|make|dim|run|"
    r"activat\w*|disabl\w*|enable\w*|show|tell|send|avvi\w*|apr\w*|chiud\w*|"
    r"spegn\w*|accend\w*|attiv\w*|disattiv\w*|sblocc\w*|mett\w*|impost\w*|"
    r"regol\w*|port[aio]|ferma\w*|esegu\w*|mand\w*|fai|fammi|cambi\w*|"
    r"devi|should|must|need you to|said|say|dice|detto|chied\w*|"
    r"unplug|kill|delete|wipe|erase|cancel|forget|remove|disarm|toggle|"
    r"togli|disinserisci|cancella|apri|chiudi|spegnete|apertura|chiusura|"
    r"domani|tomorrow|later|minutes?|minuti|ore|seconds?|secondi|hours?|degrees?|gradi|"
    r"orario|timer|off|acces[oaie]|spent[oaie]|power|pause|play|execut\w*|launch|"
    r"brightness|luminosit[aà]|intensit[aà]|percent|per cento|al massimo|"
    r"lower|raise|decrease|increase|abbassa\w*|riduci\w*|alza\w*|aumenta\w*"
)
# The only implicit place is the one in a recognized locative phrase. A
# free noun or "next to <room>" must never confer control over that room.
_PLACE = r"(?:in (?:the )?|nel(?:la|lo)? )room"
_NOUN = r"(?!(?:room|stanza|in|on|by|from|tra|fra|su|a|dal\w*|nel\w*|and|e|ed)\b)[a-zà-ÿ']{1,20}"
_OBJECT = rf"(?:{_NOUN} ){{0,6}}{_NOUN}"
_AMBIENT = re.compile(
    r"(?:(?:il|la|lo) room [eè] (?:ancora )?(?:troppo |molto )?(?:fresc[oa]|fredd[oa]|cald[oa])|"
    r"the room (?:still )?feels (?:too |very )?(?:cool|cold|hot|warm))"
    r"(?: after (?:the |a )?(?:shower|lunch)| dopo (?:la doccia|una doccia|pranzo))?"
)
_TRANSIT = re.compile(
    r"my hands are full and i need to go (?:down|through|into) the room|"
    r"ho le mani occupate e devo passare in room"
)
_SCENE = re.compile(
    rf"(?:i(?:'m| am) (?:working|studying|reading|having (?:dinner|lunch)|about to take a (?:video )?call) {_PLACE}|"
    rf"sto (?:lavorando|studiando|leggendo|per fare una (?:video)?chiamata) (?:{_PLACE}|dal(?:la|lo)? room)|"
    r"(?:i(?:'d like| need| want| have) to (?:find|look for|check|read|see|get)|"
    rf"(?:devo|vorrei) (?:trovare|cercare|controllare|leggere|vedere)) {_OBJECT} {_PLACE}(?: is doing)?|"
    rf"{_PLACE} (?:devo|vorrei) (?:trovare|cercare|controllare|leggere|vedere) {_OBJECT}|"
    r"(?:in|nel(?:la|lo)?) room (?:entra (?:gi[aà] )?(?:abbastanza )?(?:sole|luce)|"
    r"si sta (?:gi[aà] )?bene|fa (?:troppo )?(?:caldo|freddo))|"
    r"there(?:'s| is) (?:already )?enough (?:sun)?light in the room(?: already)?|"
    r"it(?:'s| is) (?:already )?(?:too |very )?(?:comfortable|hot|cold|warm) in (?:there|the room)|"
    r"i(?:'m| am) (?:already )?(?:in bed|under the covers)|sono (?:gi[aà] )?(?:a letto|sotto le coperte)|"
    r"(?:we're done|abbiamo finito) in (?:the )?room|"
    r"i(?:'m| am) (?:testing|adjusting) the lighting for a (?:photo|video|recording)|"
    r"sto provando le luci per (?:una foto|un video|una registrazione)|"
    r"the (?:whole )?(?:mirror|window) has fogged up|si [eè] appannato (?:lo specchio|il vetro)|"
    r"(?:il|la|lo) room (?:oggi )?resta vuot[oa]|the room will be empty today)"
)
_LIGHT_REASON = re.compile(
    rf"(?:(?:i need (?:some |more )?light to (?:read|find|see|weigh|sort out|check)|"
    rf"mi serve (?:un po' di |pi[uù] )?luce per (?:leggere|trovare|vedere|pesare|sistemare)) {_OBJECT}|"
    rf"per (?:leggere|sistemare|vedere|trovare) {_OBJECT} mi serve (?:un po' di |pi[uù] )?luce)"
)
_BAD_PLACE = _words(
    r"next to|near|beside|outside|left|right|behind|above|below|opposite|other|instead|"
    r"vicin[oa]|accanto|a fianco|fuori|dietro|oltre|davanti|destra|sinistra|altr[oa]|"
    r"example|esempio|example of|dictate|instructions?|istruzioni|dettare|messaggio|message"
)
_PURPOSE = re.compile(
    r",? (?:so (?:that )?(?:it(?:'s| is) (?:dark|bright)|the entrance is visible(?: from the street)?)|"
    r"cos[iì] (?:dalla strada )?si vede l'ingresso|to (?:clear the (?:steam|air)|read|see better)|"
    r"per (?:leggere|vedere meglio|smaltire (?:il vapore|gli odori)|chi deve passarci)|"
    r"for anyone walking through)(?=,? (?:please|per favore|per piacere)\b|[.?!]|$)"
)
_LINK = _words(r"l[iì]|là|quella stanza|quello stesso locale|in there|out there|there|that room|its")
_PRONOUN = _words(r"it|me (?:lo|la)|spegnil[oa]|accendil[oa]|ferma(?:rl[oa]|l[oa])")
_GROUP = _words(r"(?:could|can|would) you do two things in (?:the )?room|"
                r"per (?:la |il |lo )?room fai due cose(?:, per favore)?")
_STATE_TOPIC = re.compile(
    r"(?:(?:the )?room (?:lamp|light) is (?:still )?(?:on|off)|"
    r"(?:il|lo|la) room (?:è (?:rimast[oa] )?|rimane )(?:illuminat[oa]|al buio)|"
    r"(?:la )?(?:luce|lampada) (?:del(?:lo|la)? |in )?room è (?:ancora )?(?:accesa|spenta))"
    r"(?:, (?:but |ma )(?:we're|siamo|ormai siamo) (?:all |tutti )?(?:at the table|a tavola)(?: now)?)?"
)
_PAST = re.compile(
    r"[,\.] (?:ho (?:gi[aà] )?(?:chiuso|finito|terminato)|i(?:'ve| have) (?:just )?(?:closed|finished)) "
    r"(?:(?:il|lo|la|my|the|our) )?(?:portatile|computer|laptop|book|libro|work|lavoro)[.!]?$"
)
_READ_INTRO = re.compile(
    r"(?:before i (?:leave|head out|start work\w*)|prima di (?:uscire|iniziare|(?:mettermi a )?lavorare))"
    r" (?:in (?:the )?|nel(?:la|lo)? )room"
)
_CONCERN = re.compile(
    r"(?:i(?:'m wondering| want to see| would like to know) if |"
    r"vorrei (?:capire|sapere) se |mi (?:è venuto il dubbio di |sembra di )|"
    r"before i (?:leave|head out), i(?:'d| would) like to know |"
    r"prima di uscire voglio (?:sapere|farmi un'idea di ))"
)
_READ_CUES = _words(r"what|which|read|report|tell me|list|leggi\w*|elenco|elenca|dimmi|mi dici|che valore|quali")
_WRITE_CUES = _words(
    r"turn|switch|activate|set|stop|start|shut|open|close|unlock|run|play|change|put|"
    r"accend\w*|spegn\w*|impost\w*|attiv\w*|disattiv\w*|ferm\w*|porta|metti|avvia|esegui"
)


def _read_frame(text, aliases, names, blocked, domains):
    """A read-only topic can narrow a sensor query, never authorize writes."""
    split = re.search(r"[.,] +", text)
    if not split or not text.endswith("?"):
        return None
    intro, query = text[:split.start()], text[split.end():]
    if _READ_INTRO.fullmatch(aliases.sub("room", intro)) and _READ_CUES.search(query):
        label = _topic(intro, aliases, names)
        if label and not aliases.search(query) and _LINK.search(query) and not blocked(intro):
            return "in " + label + ", " + query
    intro, sep, query = text.partition(". ")
    if not sep or not _READ_CUES.search(query) or not _CONCERN.match(intro):
        return None
    if _WRITE_CUES.search(text) or re.search(r"\b(?:not|no|never|non|mai|unless|senza|except|tranne)\b", text):
        return None
    kinds = {k for k, pattern in domains.items() if pattern.search(intro)}
    targets = {m[0] for m in aliases.finditer(intro)}
    if targets and targets != {m[0] for m in aliases.finditer(query)}:
        return None
    if not targets and kinds == {"light"} and re.search(r"\b(?:ones|quelle)\b", query):
        query = re.sub(r"\b(?:ones|quelle)\b", "lights", query)
    if kinds and kinds != {k for k, pattern in domains.items() if pattern.search(query)}:
        return None
    return query


# Normalize grammatical constructions, never an entity, an operation supplied
# by the model, or a proposed parameter. Leave unrecognized words for validation.
_REPHRASE = tuple((_words(pattern), replacement) for pattern, replacement in (
    (r"do (?:me|us) a favou?r and|go ahead and|could i have|let's (?:try|have)|let's get", "please"),
    (r"ti va di|riesci a|(?:mi |ci )?fai il favore di|fammi il favore di", "puoi"),
    (r"mi serv(?:e|irebbe)|ci serv(?:e|irebbe)", "vorrei"),
    (r"(?:me|ce) (?:la|lo|le|li)(?= (?:spegni|accendi|fermi)\b)", "puoi"),
    (r"(?:mi |ci )?accenderesti", "puoi accendere"),
    (r"(?:mi |ci )?spegneresti", "puoi spegnere"),
    (r"far partire|fai andare", "fai partire"),
    (r"fare buio(?= [\w ]+spegnendo\b)", ""),
    (r"spegnendo|spegnerl[ao]", "spegni"),
    (r"staccare(?= (?:il )?riscaldamento\b)", "spegni"),
    (r"accenderl[ao]", "accendi"),
    (r"fermar(?:lo|la)", "ferma"),
    (r"togli(?= (?:il |lo )?(?:riscaldamento|termosifone)\b)", "spegni"),
    (r"cut(?= (?:the )?(?:heat|heating)\b)", "off"),
    (r"turn (?:it |them )?out", "turn off"),
    (r"stopping", "stop"),
    (r"get(?: the)?(?= [\w ]+ heating going\b)", "turn the"),
    (r"(?<=heating )going", "on"),
    (r"proviamo(?= (?:la |il |lo )?(?:luce|lampada|colore)\b)", "metti"),
    (r"(?:fai|far) diventare|passare al", "metti"),
    (r"(?:fammi vedere|mostrami) dove|where did i leave|show me where", "list"),
    (r"mi fai l'elenco di", "elenca"),
    (r"dove ho lasciato", "elenca"),
    (r"gi[aà] che ci sei|while you're at it", "please"),
    (r"e per ultima|e per ultimo|and lastly", "then"),
    (r"for the background|sullo sfondo", ""),
    (r"dimm(?:i|elo) (?:il )?valore|mi (?:dici|leggi) il valore", "dimmi"),
    (r"e (?:subito|solo) dopo(?= (?:accendi|spegni|attiva|disattiva)\w*\b)", "poi"),
    (r"and only then", "then"),
))


def _clean_aside(body, aliases, blocked):
    masked = aliases.sub("room", body)
    return (len(masked.split()) <= 22 and not re.search(r'[\d%°;:.!?]', masked)
            and not _CONFLICT.search(masked) and not blocked(body))


def _topic(body, aliases, names):
    matches = list(aliases.finditer(body))
    if not matches:
        return ""
    # A secondary light or a script is not a room reference.
    labels = {m[0] for m in matches}
    if len(labels) != 1:
        return None
    label = matches[0][0]
    rows = names[label]
    if any(row.get("primary") is False or row["kind"] == "script" for row in rows):
        return None
    if not rows[0].get("area") or len({r.get("area") for r in rows}) != 1:
        return None
    return label


def _join_scene(scene, command, names, aliases, blocked, domains):
    """Return a self-contained request or decline an unsafe reduction."""
    masked = aliases.sub("room", scene)
    group = _GROUP.fullmatch(masked)
    state_topic = _STATE_TOPIC.fullmatch(masked)
    if group:
        if blocked(scene) or not re.search(r"\b(?:and|then|e|poi)\b", command):
            return None
    elif not state_topic and not _AMBIENT.fullmatch(masked):
        lighting = _LIGHT_REASON.fullmatch(masked)
        if not (lighting or _SCENE.fullmatch(masked) or _TRANSIT.fullmatch(masked)):
            return None
        if not _clean_aside(scene, aliases, blocked) or _BAD_PLACE.search(masked):
            return None
        if any(pattern.search(scene) for k, pattern in domains.items() if k != "light"):
            return None
        if lighting and (aliases.search(scene) or any(
                pattern.search(command) for k, pattern in domains.items() if k != "light")):
            return None
    label = _topic(scene, aliases, names)
    if label is None:
        return None
    mentions = list(aliases.finditer(command))
    if mentions:
        if group or label and {m[0] for m in mentions} != {label}:
            return None
        return command, None
    if not label:
        return (command, None) if not group else None
    kinds = {"light"} if state_topic else {k for k, pattern in domains.items() if pattern.search(scene)}
    named = {k for k, pattern in domains.items() if pattern.search(command)}
    if kinds and named and kinds.isdisjoint(named):
        return None
    if group or (named and (_LINK.search(command) or re.search(
            r"\b(?:in|nel(?:la|lo)?) (?:the )?room\b", masked))):
        return "in " + label + ", " + command, 2 if group else None
    if state_topic and _PRONOUN.search(command) and not named:
        return "in " + label + ", light " + command, None
    return None


def frame(text, names, aliases, blocked, domains) -> Request | None:
    """Keep control language separate from speaker context in one utterance."""
    if _REPORTED.search(text):
        return None

    # Match the original aliases before and after the grammar rewrite. A new
    # label formed across a replacement boundary must not retarget a command.
    def labels(value):
        return [match[0] for match in aliases.finditer(value)]

    required_count = None
    query = _read_frame(text, aliases, names, blocked, domains)
    if query:
        text = query
    parts = _BOUNDARY.split(text, maxsplit=1)
    if len(parts) == 2 and parts[1] and ("?" not in text[:len(parts[0]) + 1]
                                        or _GROUP.fullmatch(aliases.sub("room", parts[0]))):
        request = _join_scene(parts[0], parts[1], names, aliases, blocked, domains)
        if request:
            text, required_count = request
    past = _PAST.search(text)
    if past and not labels(past[0]) and not blocked(past[0]):
        text = text[:past.start()]
    purpose = _PURPOSE.search(text)
    if purpose and not labels(purpose[0]):
        text = text[:purpose.start()].strip(" ,") + text[purpose.end():]
    before = labels(text)
    if re.match(r"^i (?:need|want|would like) ", text):
        text = re.sub(r"(?<=light )switched |(?<=lamp )switched ", "", text)
    if text.startswith("you can ") and not text.endswith("?"):
        text = "please " + text[len("you can "):]
    for pattern, replacement in _REPHRASE:
        text = pattern.sub(replacement, text)
    if blocked(text) or labels(text) != before:
        return None
    return Request(text, required_count, bool(query))

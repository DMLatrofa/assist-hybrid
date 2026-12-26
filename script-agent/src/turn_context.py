"""Separate operational history from text suitable for the conversational provider."""
import re

from action_validation import _intent, words

# Never copy raw tool arguments, IDs, transcripts, or assistant output from a
# home turn into the external conversation. Construct a new human-readable line.
_LABEL = re.compile(r"[^\W\d_][^\W_]*(?:[ ’'-][^\W_]+){0,7}")
_IDENTIFIER = re.compile(
    r"(?i)(?:\b[a-z_][\w-]*(?:\.\w+)+\b|\b\w*_\w+\b|\b[a-f0-9]{24,}\b|"
    r"\b[a-f0-9]{8}(?:-[a-f0-9]{4}){3}-[a-f0-9]{12}\b|\b[0-9A-HJKMNP-TV-Z]{26}\b|"
    r"\b(?:\d{1,3}\.){3}\d{1,3}\b)"
)
DISPATCH_MESSAGES = {
    "target-unavailable": "Destinazione indisponibile in Home Assistant. Invio annullato.",
    "script-unavailable": "Lo script è indisponibile in Home Assistant. Invio annullato.",
    "service-not-sent": "Non sono riuscito a inviare il comando a Home Assistant.",
    "service-rejected": "Home Assistant ha rifiutato il comando.",
    "service-error": "Esito incerto. Verifica lo stato in Home Assistant.",
    "client-disconnected": "Richiesta interrotta. Invio annullato.",
}
_OUTCOME = {
    **DISPATCH_MESSAGES,
    "accepted": "Home Assistant ha accettato il comando. Stato fisico non verificato.",
    "action": "Simulazione. Nessun comando inviato.",
    "error": DISPATCH_MESSAGES["service-error"],
    "partial-availability": "Home Assistant ha accettato il comando. Alcune luci risultavano non disponibili.",
    "partial-dispatch": "Home Assistant ha accettato solo una parte dei comandi.",
    "partial-unknown": "Home Assistant ha accettato una parte dei comandi. L'esito dell'ultimo invio è incerto.",
}
_LAST_COMMAND = re.compile(
    r"qual [èe](?: stato)? (?:"
    r"(?:il (?:mio )?ultimo|l['’]ultimo) comando(?: e qual [èe](?: stato)? l['’]esito)?|"
    r"l['’]esito (?:dell['’]ultimo|del mio ultimo) comando)[?!.]?", re.I
)


def last_command_reply(text, turns):
    """Report the recorded outcome verbatim instead of inferring physical state."""
    if not _LAST_COMMAND.fullmatch(" ".join(text.split())):
        return None
    for turn in reversed(turns):
        outcome = turn.outcome or turn.kind
        if outcome not in _OUTCOME or (outcome == "error" and not turn.command):
            continue
        prefix = f"«{turn.command}». " if turn.command else ""
        return prefix + _OUTCOME[outcome]
    return "Non trovo comandi recenti in questa chat."


def chat_text(text):
    return _IDENTIFIER.sub("[omesso]", text)


def spoken_command(catalog, text, calls, *, labels_from=None):
    """Describe only a validated request using labels resolved at that turn."""
    intents, units = _intent(text)
    if len(intents) != 1:
        return ""
    verb = {"on": "Accendi", "off": "Spegni", "set": "Imposta"}.get(next(iter(intents)))
    if not verb:
        return ""
    labels = []
    tokens = " " + " ".join(words(text if labels_from is None else labels_from)) + " "
    for call in calls:
        tool = catalog.tools[call.tool_id]
        for field, names in tool.name_map.items():
            value = call.variables.get(field)
            for target in value if isinstance(value, list) else [value]:
                if not target:
                    continue
                choices = [name for name, ids in names.items()
                           if ids == [target] and len(name) <= 64 and _LABEL.fullmatch(name)
                           and not _IDENTIFIER.search(name)
                           and " " + " ".join(words(name)) + " " in tokens]
                if not choices:
                    return ""
                labels.append(max(choices, key=len))
    if not labels:
        return ""
    result = verb + " " + ", ".join(dict.fromkeys(labels))
    if len(units) == 1:
        unit, values = next(iter(units.items()))
        suffix = {"degrees": " gradi", "percent": "%", "kelvin": " kelvin"}.get(unit)
        if suffix and len(set(values)) == 1:
            result += " a " + str(values[0]).removesuffix(".0").replace(".", ",") + suffix
    return result


def conversation_history(turns, share_home):
    result = []
    for turn in turns:
        if turn.kind == "chat":
            result.append(dict(user=chat_text(turn.user), assistant=chat_text(turn.assistant), kind="chat"))
        elif share_home and turn.command and (outcome := turn.outcome or turn.kind) in _OUTCOME:
            result.append(dict(user=turn.command, assistant=_OUTCOME[outcome], kind="home"))
    return result


def model_actions(calls):
    """Keep useful scalar values for local planning, never satellite metadata."""
    actions = []
    for call in calls:
        params = {name: v for name, v in call.variables.items()
                  if name != "satellite" and (type(v) in (int, float, bool) or
                                             (name == "action" and v in ("on", "off")))}
        actions.append(dict(script=call.script_id, variables=params))
    return tuple(actions)

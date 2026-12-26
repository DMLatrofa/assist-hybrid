"""Parse explicit Italian requests for a single literal voice alias."""

import re
import unicodedata

_MAX_LABEL_LENGTH = 100
_FROM_NOW = r"(?:da ora in poi(?: *, *| +))?"
_MARKER = re.compile(
    r"\b(?:quando[\s,:]+(?:non[\s,:]+)?dico|"
    r"aggiung(?:i|ere|essi)[\s,:]+(?:l['’]\s*)?alias)\b",
    re.IGNORECASE,
)
_DEFINITION = re.compile(rf"{_FROM_NOW}quando dico\b *(?:[:,] *)?", re.IGNORECASE)
_ADDITION = re.compile(rf"{_FROM_NOW}aggiungi (?:l['’])?alias\b *:? *", re.IGNORECASE)
_HYPOTHESIS = re.compile(r"\bse[\s,:]+(?:non[\s,:]+)?(?:dico|dicessi)\b", re.I)
_MEANS = re.compile(r"\bintendo\b *(?:[:,] *)?", re.IGNORECASE)
_TO = re.compile(r"(?<= )a(?= )", re.IGNORECASE)
_QUOTES = {'"': '"', "'": "'", "“": "”", "„": "“", "«": "»", "‘": "’"}
_LABEL = re.compile(r"[^\W_]+(?:[ '’-][^\W_]+)*")
_REGISTRY_ID = re.compile(r"(?:[a-f0-9]{32}|[a-f0-9]{8}(?:-[a-f0-9]{4}){3}-[a-f0-9]{12})", re.I)
_WORD = re.compile(r"[^\W_]+")
_DOOR_NAME = re.compile(r"^(?:la )?porta (?:d(?:ell)?['’]|(?:di|del|dello|della|dei|degli|delle) )")
_CONTROL_WORDS = frozenset("""
    accendi accendila accendile accendili accendilo accendere attiva attivala abilita avvia
    spegni spegnila spegnile spegnili spegnilo spegnere disattiva disabilita ferma interrompi
    alza alzala alzalo abbassa abbassala abbassalo aumenta diminuisci riduci
    apri aprila aprilo aprire chiudi chiudila chiudilo chiudere blocca sblocca esegui aziona
    metti mettiamo mettila mettilo mettile mettili regola imposta porta portala portalo cambia
    rispondi dimmi mostra fammi fai ignora salta ripeti ricomincia puoi potresti vorrei
    chiama denomina rinomina aggiungi crea alias intendo rimuovi elimina salva modifica
    sì si no non conferma confermo annulla annolla anolla cancella lascia
    e ed o od oppure poi quindi invece altrimenti quando se
    tutto tutta tutti tutte nessuno nessuna
    cancel confirm start stop open close turn set dim on off yes
""".split())
_REQUEST_HELP = 'Di’ «Quando dico nuovo nome, intendo nome attuale».'
_UNSAFE_NAME = "Usa nomi pronunciabili senza comandi."


def _control_character(char: str) -> bool:
    return unicodedata.category(char).startswith("C") or char in "\u2028\u2029"


def _has_marker(text: str) -> bool:
    return bool(_MARKER.search(text) or (_HYPOTHESIS.search(text) and _MEANS.search(text)))


def is_alias_request(text: str) -> bool:
    """Keep even malformed requests with an explicit alias marker in this flow."""
    if _has_marker(text):
        return True
    if not any(map(_control_character, text)):
        return False

    # Recognition ignores control characters only to route the text to rejection.
    for replacement in ("", " "):
        visible = "".join(
            (" " if char.isspace() else replacement) if _control_character(char) else char
            for char in text
        )
        if _has_marker(visible):
            return True
    return False


def safe_alias(value: str) -> bool:
    """Check that a label is a literal spoken name and contains no control vocabulary."""
    if any(map(_control_character, value)):
        return False
    label = " ".join(unicodedata.normalize("NFC", value).split())
    if (len(label) > _MAX_LABEL_LENGTH or not _LABEL.fullmatch(label)
            or _REGISTRY_ID.fullmatch(label) or not any(char.isalpha() for char in label)):
        return False
    label = label.casefold()
    words = _WORD.findall(label)
    if _DOOR_NAME.match(label):
        words.remove("porta")
    return not _CONTROL_WORDS.intersection(words)


def _literal(value: str) -> str:
    value = value.strip()
    if len(value) >= 2 and _QUOTES.get(value[0]) == value[-1]:
        return value[1:-1].strip()
    return value


def parse_alias_request(text: str, *, allow_missing_destination=False) -> tuple[str, str] | None:
    """Return the new alias and the current name, or reject an unsafe alias request."""
    if not is_alias_request(text):
        return None
    if any(map(_control_character, text)):
        raise ValueError(_UNSAFE_NAME)

    clean = " ".join(unicodedata.normalize("NFC", text).split())
    if clean.endswith((".", "!")):
        clean = clean[:-1].rstrip()

    definition = _DEFINITION.match(clean)
    if definition:
        body = clean[definition.end():]
        delimiter = _MEANS.search(body)
        if not delimiter and not allow_missing_destination:
            raise ValueError(_REQUEST_HELP)
        alias = _literal((body[:delimiter.start()] if delimiter else body).rstrip().removesuffix(","))
        destination = _literal(body[delimiter.end():]) if delimiter else ""
        if not alias or (not destination and not allow_missing_destination):
            raise ValueError(_REQUEST_HELP)
        if not safe_alias(alias) or (destination and not safe_alias(destination)):
            raise ValueError(_UNSAFE_NAME)
        return alias, destination

    addition = _ADDITION.match(clean)
    if addition:
        body = clean[addition.end():]
        if len(body) > 2 * (_MAX_LABEL_LENGTH + 4) + len(" a "):
            raise ValueError(_UNSAFE_NAME)
        names = []
        for delimiter in _TO.finditer(body):
            alias = _literal(body[:delimiter.start()])
            destination = _literal(body[delimiter.end():])
            if safe_alias(alias) and safe_alias(destination):
                names.append((alias, destination))
        if len(names) == 1:
            return names[0]
        raise ValueError('Di’ «Aggiungi l’alias “nuovo nome” a “nome attuale”».')

    raise ValueError(_REQUEST_HELP)

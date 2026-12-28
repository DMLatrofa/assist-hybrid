"""Conservative rewrites of explicit commands. Target lookup always happens later."""
import re
import unicodedata

# Do not peel a command out of a longer sentence, hypothetical or correction.
_UNSAFE = re.compile(
    r"\b(?:non|no|mai|forse|senza|oppure|o|se|tranne|anzi|quando|dopo|tra|fra|"
    r"not|never|unless|without|maybe|except|or|if|when|later|after|instead|don't)\b"
)
_JOIN = re.compile(r"[,;?!]|\b(?:e|ed|poi|quindi|and|then)\b")
_IT = {"accendere": "accendi", "spegnere": "spegni", "attivare": "attiva",
       "disattivare": "disattiva", "impostare": "imposta", "mettere": "metti"}
_NOUN = r"(?:light|lamp|heating|radiator|(?:extractor )?fan)"
_LABEL = r"[a-z]+(?: [a-z]+){0,6}"


def normalize_request(text, language):
    """Only explicit polite requests can lose a question mark. Preserve bare questions."""
    lang = (language or "").replace("_", "-").split("-")[0].lower()
    if lang not in ("it", "en") or len(text) > 400 or any(
            unicodedata.category(c).startswith("C") for c in text):
        return text
    original = " ".join(text.casefold().replace("’", "'").split())
    if _UNSAFE.search(original):
        return text
    body = re.sub(r"[.!?]$", "", original)
    if lang == "it":
        body = re.sub(r"^per favore,? |,? (?:per favore|grazie)$", "", body)
        polite = re.fullmatch(r"(?:mi (accendi|spegni|attivi|disattivi|imposti|metti)|"
                              r"(?:puoi|potresti) (?:per favore )?(\w+)) (.+)", body)
        if polite:
            verb = ({"attivi": "attiva", "disattivi": "disattiva", "imposti": "imposta"}
                    .get(polite[1], polite[1]) if polite[1] else _IT.get(polite[2]))
            if not verb:
                return text
            body = verb + " " + polite[3]
    else:
        body = re.sub(r"^please,? |,? (?:please|thanks|for me)$", "", body)
        polite = re.fullmatch(r"(?:can|could|would) you (?:please )?((?:turn|switch|set|dim) .+)", body)
        if polite:
            body = polite[1]
    if (original.endswith("?") and not polite) or _JOIN.search(body):
        return text
    if lang == "it":
        body = re.sub(r"^togli (?:la )?luce ", "spegni la luce ", body)
        body = re.sub(r"^fammi luce ", "accendi la luce ", body)
        body = re.sub(r"^(accendi|spegni) (?:l'|lo |il )?aspiratore (?:del |in )?bagno$",
                      r"\1 la ventola del bagno", body)
        if not re.match(r"^(?:accendi|spegni|attiva|disattiva|metti|imposta|porta|luce|la luce) ", body):
            return text
        body = re.sub(r"^((?:la )?luce [a-zà-ù ]+) al massimo$", r"\1 al 100%", body)
    else:
        body = re.sub(r"^light up (?:the )?(.+)$", r"turn on the \1 light", body)
        body = re.sub(r"^(turn|switch) (?:the )?(light|heating|radiator) (on|off) in (.+)$",
                      r"\1 \3 the \2 in \4", body)
        particle = re.fullmatch(rf"(?:(?:turn|switch) )?(?:the )?({_LABEL} {_NOUN}) (on|off)", body)
        if particle and not set(particle[1].split()) & {"turn", "switch", "on", "off", "set"}:
            body = f"turn {particle[2]} the {particle[1]}"
        if not re.match(r"^(?:turn|switch|set|dim) ", body):
            return text
    return body if body != original.rstrip(".!") else text

"""Italian Studio light colors. Only the shade is sent to the local model."""
import colorsys
import re
import unicodedata

SCRIPT = "script_agent_colore_studio"

# Hue in degrees, saturation in percent. Brightness is independent of the hue.
PALETTE = {
    "rosso": [0, 100],
    "arancione": [30, 100],
    "giallo": [60, 100],
    "lime": [90, 100],
    "verde": [120, 100],
    "turchese": [174, 71],
    "ciano": [180, 100],
    "azzurro": [210, 100],
    "blu": [240, 100],
    "indaco": [275, 100],
    "viola": [285, 100],
    "lilla": [300, 24],
    "magenta": [300, 100],
    "rosa": [330, 55],
}

ALIASES = {
    "rossa": "rosso", "gialla": "giallo", "azzurra": "azzurro",
    "arancio": "arancione", "fucsia": "magenta", "fuchsia": "magenta",
    "violetto": "viola", "violetta": "viola", "celeste": "azzurro",
}

# The model can mix colors and interpret descriptions, but cannot select a
# target, an action or a brightness. A bare room name is never a color request.
_ROOM = r"(?:(?:in|nello|dello|di) )?studio"
_REQUEST = re.compile(
    rf"(?:(?:metti|imposta|accendi) )?(?:la )?"
    rf"(?:(?:(?:luce|lampada) {_ROOM}|scrivania),? (?P<after>.+)"
    rf"|(?:luce|lampada) (?P<before>.+?) {_ROOM})"
)
_PREFIX = re.compile(r"^(?:(?:su|a|di) )?(?:un |una )?(?P<explicit>colore? )?")
_OTHER = set("""
    acquamarina ambra ametista avorio beige bordeaux borgogna bronzo carminio
    cobalto corallo cremisi lampone lavanda limone malva menta ocra oro
    ottanio pesca petrolio porpora rame rubino salmone salvia smeraldo
    terracotta vinaccia zaffiro pervinca senape glicine albicocca amaranto
    giada zafferano chartreuse prugna iris mandarino malachite
    ciliegia fragola ruggine vermiglio pistacchio orchidea mirtillo
    """.split())
_NAMES = PALETTE.keys() | ALIASES.keys() | _OTHER
_COMPOUNDS = (
    "verde (?:acqua|menta|bottiglia|salvia|smeraldo|bosco|mela)|blu (?:notte|mare|cobalto|petrolio)"
    "|rosa (?:antico|confetto|shocking|pesca|salmone)|azzurr[ao] (?:cielo|polvere)"
    "|giall[ao] (?:sole|limone|senape)|ross[ao] (?:rubino|corallo)|carta da zucchero"
)
_BASE = "(?:" + _COMPOUNDS + "|" + "|".join(sorted(_NAMES)) + ")"
_QUALITY = (
    r"(?:(?:molto|leggermente|appena|un po['’]?|più|meno) )?"
    r"(?:(?:chiar|scur|cald|fredd|pallid|acces|intens|satur|delicat|desaturat|elettric|"
    r"profond|viv|legger)[oa]|tenue|pastello|brillante|fluo|neon|vivace)"
)
_BLEND = (r"(?:(?:leggermente )?(?:tendente|che tende) (?:al |alla |all['’]|a |verso (?:il )?)"
          r"|con (?:una punta di|sfumature di) |verso (?:il )?|quasi |sul |sulla )")
_SHADE = re.compile(rf"{_BASE}(?: {_QUALITY})?(?: {_BLEND}{_BASE})?")
_COMPOSITE = re.compile(rf"(?:{_COMPOUNDS})|(?:{_BLEND})")
_COLOR_WORDS = _NAMES | {"bianco", "bianca", "color", "colore", "tramonto"}


def mentions_color(text):
    return ("carta da zucchero" in text.casefold()
            or bool(_COLOR_WORDS.intersection(re.findall(r"[a-z]+", text.casefold()))))


def description(text):
    """Extract one complete, unambiguous color description for this bulb."""
    clean = " ".join(unicodedata.normalize("NFC", text).casefold().split())
    match = _REQUEST.fullmatch(clean.removesuffix(".").removesuffix("!"))
    if not match:
        return None
    raw = match["after"] or match["before"]
    prefix = _PREFIX.match(raw)
    phrase = raw[prefix.end():]
    if not _SHADE.fullmatch(phrase) and not (prefix["explicit"] and phrase == "tramonto"):
        return None
    return ALIASES.get(phrase, phrase)


def proposal(hs):
    hue, saturation = hs
    return SCRIPT, {"target": "scrivania", "tonalita": hue, "saturazione": saturation}


def _anchors(phrase):
    return [PALETTE[name][0] for word in re.findall("[a-z]+", phrase)
            if (name := ALIASES.get(word, word)) in PALETTE]


def _distance(start, end):
    """Signed shortest arc, including through red at zero degrees."""
    return (end - start + 180) % 360 - 180


def _blend(phrase, hue):
    """A small model can reverse a tint. Keep its distance on the requested side."""
    anchors = _anchors(phrase)
    if len(anchors) != 2 or anchors[0] == anchors[1]:
        return hue
    base, accent = anchors
    arc = _distance(base, accent)
    offset = abs(_distance(base, hue))
    if abs(arc) > 120 or offset > 65 or abs(_distance(accent, hue)) > 65:
        return None
    if not 0 < offset < abs(arc):
        offset = round(abs(arc) / 2)
    if "punta di" in phrase or "leggermente" in phrase:
        offset = min(offset, abs(arc) // 4)
    return (base + (offset if arc > 0 else -offset)) % 360


def valid_shade(phrase, hs):
    """Reject grey, out-of-range values and hues contradicting a named color."""
    if not isinstance(hs, (tuple, list)) or len(hs) != 2:
        return False
    h, s = hs
    if type(h) is not int or type(s) is not int or not (0 <= h < 360 and 1 <= s <= 100):
        return False
    anchors = _anchors(phrase)
    if len(anchors) == 2 and anchors[0] != anchors[1]:
        return _blend(phrase, h) == h
    tolerance = 65 if _COMPOSITE.search(phrase) else 35
    return all(abs(_distance(anchor, h)) <= tolerance for anchor in anchors)


def interpret(llm, phrase):
    """Run on the same serialized worker as Gemma's tool calls, without tools."""
    prompt = ("Convert one Italian color description to a single RGB hex color. "
              "Respond ONLY with #RRGGBB, or ? if unclear or contradictory. "
              "No explanation. Italian color: " + phrase)
    # This prompt has no tool definitions. Without restoring the warm prefix
    # the next home command has to prefill the entire HA tool catalog again.
    previous = llm.save_state()
    try:
        response = llm.create_chat_completion(
            messages=[{"role": "user", "content": prompt}], temperature=0, max_tokens=16)
    finally:
        llm.load_state(previous)
    choice = response["choices"][0]
    message = choice["message"]
    content = message.get("content")
    if (choice.get("finish_reason") != "stop" or message.get("tool_calls")
            or not isinstance(content, str) or not re.fullmatch(r"#[a-fA-F0-9]{6}", content.strip())):
        return None
    rgb = bytes.fromhex(content.strip()[1:])
    hue, saturation, _ = colorsys.rgb_to_hsv(*(c / 255 for c in rgb))
    hs = _blend(phrase, round(hue * 360) % 360), round(saturation * 100)
    return hs if valid_shade(phrase, hs) else None

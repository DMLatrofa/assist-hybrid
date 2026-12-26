"""Private identifiers for installations using the reference Italian HA scripts."""
import json
import os
from pathlib import Path
import re

FILE = "script-bindings.json"
LIMIT = 8192
DEFAULTS = {
    "kitchen": "light.cucina_principale", "living": "light.salone_principale",
    "bedroom": "light.camera_principale", "bathroom": "light.bagno_principale",
    "veranda": "light.veranda_principale", "outside": "light.ingresso_esterno",
    "office": "light.esempio_studio", "second_office": "light.esempio_hobby",
    "hall_a": "light.corridoio_a", "hall_b": "light.corridoio_b",
    "kitchen_relay": "switch.interruttore_cucina", "kitchen_led": "switch.led_cucina",
    "office_script": "assist_scrivania", "office_sensor": "termometro_studio",
    "second_sensor": "termometro_hobby", "second_label": "esempio_hobby",
    "second_name": "hobby", "second_variant": "obby", "second_short": "obi",
}


def validate(raw):
    if not isinstance(raw, dict) or raw.keys() != DEFAULTS.keys():
        raise ValueError("Expected the complete reference script bindings.")
    for key, default in DEFAULTS.items():
        domain = default.rpartition(".")[0]
        pattern = re.escape(domain + ".") if domain else ""
        pattern += "[a-z]{2,24}" if key in ("second_name", "second_variant", "second_short") else "[a-z0-9_]{1,96}"
        if not isinstance(raw[key], str) or not re.fullmatch(pattern, raw[key]):
            raise ValueError(f"Invalid script binding for {key}")
    entities = [v for k, v in raw.items() if "." in DEFAULTS[k]]
    if (len(set(entities)) != len(entities)
            or set(entities) & {"light.luce_salone", "light.led_corridoio", "switch.luce_studio"}
            or raw["office_script"] == "script_agent_luci_singole"
            or raw["second_sensor"] == raw["office_sensor"]
            or len({raw["second_name"], raw["second_variant"], raw["second_short"]}) != 3):
        raise ValueError("Script roles must be distinct.")
    return raw


def parse(data):
    def unique(pairs):
        values = dict(pairs)
        if len(values) != len(pairs):
            raise ValueError("Duplicate script binding.")
        return values
    return validate(json.loads(data, object_pairs_hook=unique))


def load(path):
    if path.is_symlink():
        raise ValueError("Use a regular file for script bindings.")
    if not path.exists():
        return DEFAULTS
    if not path.is_file() or path.stat().st_size > LIMIT:
        raise ValueError("Invalid script bindings file.")
    return parse(path.read_bytes())


# Resolve once at startup so the planner, validator and speech workers agree.
_overrides = os.getenv("SCRIPT_AGENT_OVERRIDES")
BINDINGS = load(Path(_overrides).with_name(FILE)) if _overrides else DEFAULTS
SECOND = "studio " + BINDINGS["second_name"]
VARIANT = "studio " + BINDINGS["second_variant"]
SHORT = "studio " + BINDINGS["second_short"]

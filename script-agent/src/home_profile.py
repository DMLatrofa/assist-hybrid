"""Portable, explicit grants. Home Assistant is the upper bound on this catalog."""
import json
import os
from pathlib import Path
import re
import tempfile

FILE = "home-profile.json"
LIMIT = 524288
EMPTY = {"active": False, "degrees": None, "items": []}
ID = re.compile(r"(?:light|climate|script|sensor|todo)\.[a-z0-9_]+")
ROLES = {"light": "lights", "climate": "heat", "script": "script", "todo": "shopping"}


def clean(text):
    return " ".join(text.casefold().replace("’", "'").split()).rstrip(".!?")


def degrees(value):
    if value is not None and (type(value) not in (int, float) or not 5 <= value <= 35):
        raise ValueError("Choose a temperature from 5 to 35 °C or leave it empty.")
    return value


def catalog(info):
    result = {}
    for key, entity in info.entities.items():
        if not ID.fullmatch(key) or key not in info.states:
            continue
        attrs = info.states[key].attributes
        role = ROLES.get(entity.domain)
        if entity.domain == "sensor" and attrs.get("device_class") in ("temperature", "humidity"):
            role = attrs["device_class"]
        if not role:
            continue
        members = attrs.get("entity_id", [])
        if not isinstance(members, list) or not all(isinstance(m, str) for m in members):
            continue
        if entity.platform == "group" and not members:
            continue
        area = info.areas.get(entity.area_id)
        result[key] = dict(id=key, role=role, label=entity.name or key,
                           room=getattr(area, "name", "") or "", device=entity.device_id,
                           area=entity.area_id, platform=entity.platform, members=sorted(members))
    return result


def validate(data):
    """Validate persisted settings without contacting a home during restore."""
    if (not isinstance(data, dict) or set(data) != set(EMPTY) or type(data["active"]) is not bool
            or not isinstance(data["items"], list) or len(data["items"]) > 256):
        raise ValueError("Invalid home profile.")
    degrees(data["degrees"])
    ids, names = set(), set()
    for row in data["items"]:
        if not isinstance(row, dict) or set(row) != {
            "id", "role", "label", "room", "device", "area", "platform", "members", "names", "degrees"
        }:
            raise ValueError("Invalid device settings.")
        key = row["id"]
        if not isinstance(key, str) or not ID.fullmatch(key):
            raise ValueError("Invalid entity.")
        domain = key.split(".")[0]
        if (row["role"] not in (("temperature", "humidity") if domain == "sensor" else (ROLES[domain],))
                or not isinstance(row["members"], list) or not all(isinstance(m, str) for m in row["members"])
                or not all(row[k] is None or isinstance(row[k], str)
                           for k in ("area", "platform", "device", "room", "label"))):
            raise ValueError("Invalid entity type or group.")
        if ids.intersection([key, *row["members"]]) or key in row["members"]:
            raise ValueError("Select each device only once, including group members.")
        ids.update([key, *row["members"]])
        if degrees(row["degrees"]) is not None and domain != "climate":
            raise ValueError("Only heating supports a start temperature.")
        if not isinstance(row["names"], list) or not 1 <= len(row["names"]) <= 12:
            raise ValueError("Give each selection between one and twelve spoken names.")
        for name in row["names"]:
            if (not isinstance(name, str) or clean(name) != name or
                    not re.fullmatch(r"[^\W_][\w '\-]{0,62}", name) or
                    re.search(r"\b(?:and|e|ed|non|not|never|all|tutto|tutti|tutte|ovunque|everything)\b", name)):
                raise ValueError("Use simple names without conjunctions, negations or universal selectors.")
            pair = (row["role"], name)
            if pair in names or (domain == "todo" and ("shopping", "*") in names):
                raise ValueError(f"Duplicate name or second shopping list on {key}.")
            names.add(pair)
        if domain == "todo":
            names.add(("shopping", "*"))
    return data


def prepare(body, info):
    if not isinstance(body, dict) or not isinstance(body.get("items"), list):
        raise ValueError("Invalid profile.")
    available = catalog(info)
    rows = []
    for item in body["items"]:
        if not isinstance(item, dict) or not isinstance(item.get("id"), str):
            raise ValueError("Invalid selection.")
        row = available.get(item["id"])
        if row is None or item.get("identity") != identity(row):
            raise ValueError("Exposure or device details changed. Reload and review your selection.")
        names = item.get("names")
        if not isinstance(names, list) or not all(isinstance(n, str) for n in names):
            raise ValueError("Invalid spoken names.")
        rows.append(dict(row, names=[clean(n) for n in names], degrees=item.get("degrees")))
    return validate(dict(active=body.get("active"), degrees=body.get("degrees"), items=rows))


def identity(row):
    return [row[k] for k in ("role", "device", "area", "platform", "members")]


def load(path):
    if not path.exists():
        return EMPTY
    if path.stat().st_size > LIMIT:
        raise ValueError("Home profile too large.")
    return validate(json.loads(path.read_bytes()))


def save(path: Path, data):
    write_json(path, validate(data))


def write_json(path, data):
    raw = json.dumps(data, ensure_ascii=False).encode()
    if len(raw) > LIMIT:
        raise ValueError("Home profile too large.")
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        temp = Path(handle.name)
        try:
            handle.write(raw)
            handle.flush()
            os.fsync(handle.fileno())
            os.replace(temp, path)
        finally:
            temp.unlink(missing_ok=True)


def vocabulary(profile, language):
    commands = set()
    for row in profile["items"]:
        if row["role"] not in ("lights", "heat"):
            continue
        en = language == "en"
        nouns = ("",) if row["role"] == "lights" else (
            ("heating in ", "radiator in ") if en else ("termosifone ", "riscaldamento "))
        for name in row["names"]:
            for noun in nouns:
                for verb in (("turn on", "turn off") if en else ("accendi", "spegni")):
                    commands.add(f"{verb} {noun}{name}")
    return sorted(commands)

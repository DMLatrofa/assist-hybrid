"""Loopback-only HA and tool provider for the disposable Compose demonstration."""
import asyncio
import json
import os
from pathlib import Path
import secrets
import sys
from aiohttp import web
import app

LIGHT = "light.cucina_principale"
SCRIPT = "script.script_agent_luci_singole"
CATALOG = {LIGHT: "Luce cucina", SCRIPT: "Individual lights", "climate.office": "Office radiator",
           "sensor.office": "Office temperature"}
ATTRS = {LIGHT: {"supported_color_modes": ["hs", "color_temp"]},
         "climate.office": {"hvac_modes": ["heat", "off"], "supported_features": 1,
                            "min_temp": 5, "max_temp": 30},
         "sensor.office": {"device_class": "temperature", "unit_of_measurement": "°C"}}
FIELDS = {
    "target": {"required": True, "selector": {"entity": {"filter": [{"domain": "light"}],
                                                          "include_entities": [LIGHT]}}},
    "action": {"required": True, "selector": {"select": {"options": ["on", "off"]}}},
}


async def websocket(request):
    ws = web.WebSocketResponse()
    await ws.prepare(request)
    await ws.send_json({"type": "auth_required"})
    await ws.receive_json()
    await ws.send_json({"type": "auth_ok"})
    registry = {k: dict(entity_id=k, name=v, area_id="cucina" if k == LIGHT else None)
                for k, v in CATALOG.items()}
    responses = {
        "homeassistant/expose_entity/list": {"exposed_entities": {k: {"conversation": True} for k in CATALOG}},
        "get_services": {"script": {}},
        "get_states": [dict(entity_id=k, state="21" if k == "sensor.office" else "off",
                            attributes={"friendly_name": v, **ATTRS.get(k, {})})
                       for k, v in CATALOG.items()],
        "config/floor_registry/list": [],
        "config/device_registry/list": [],
        "config/area_registry/list": [{"area_id": "cucina", "name": "Cucina"}],
        "config/entity_registry/list": list(registry.values()),
        "config/entity_registry/get_entries": registry,
        "script/config": {"config": {"alias": "Individual lights", "description": "Demo light",
                                     "fields": FIELDS}},
    }
    async for msg in ws:
        cmd = msg.json()
        kind = cmd["type"]
        reply = dict(type="result", id=cmd["id"], success=kind in responses)
        if kind in responses:
            reply["result"] = responses[kind]
        else:
            reply["error"] = {"code": "unknown_command", "message": "Demo read only"}
        await ws.send_json(reply)
    return ws


async def mock_model(_):
    return web.json_response({"choices": [{"message": {"content": "Local demo. Try asking for the time."}}]})


async def fixed_clock(_):
    return web.Response(text="2026-01-15T12:34:00+01:00")


def seed(data, host):
    providers = data / "providers.json"
    if not providers.exists():
        providers.write_text(json.dumps({"mode": "local", "tools": {
            "kind": "local", "model": "demo", "endpoint": f"http://{host}:18123/v1"}}))
    overrides = data / "overrides.yaml"
    if not overrides.exists() and os.getenv("HYBRID_DISCOVERY") != "true":
        name = SCRIPT.split(".")[1]
        overrides.write_text(json.dumps({"room_lights": {
            "cucina": {"target": LIGHT, "aliases": ["cucina", "kitchen", "cooking area"]}}, "scripts": {
            "domains": {name: ["light"]},
            "actions": {name: {v: {"action": v} for v in ("on", "off")}}}}))


def fixture():
    fake = web.Application()
    fake.router.add_get("/api/websocket", websocket)
    fake.router.add_post("/api/template", fixed_clock)
    fake.router.add_post("/v1/chat/completions", mock_model)
    return fake


async def demo():
    os.umask(0o077)
    data = Path(os.environ.get("DEMO_DIR", "/data"))
    token = data / "admin-token"
    if not token.exists():
        token.write_text(secrets.token_hex(32))
    os.environ["SCRIPT_AGENT_ADMIN_TOKEN_FILE"] = str(token)
    os.environ["SCRIPT_AGENT_HASS_TOKEN"] = "mock-only"
    seed(data, "127.0.0.1")
    fake = fixture()
    runner = web.AppRunner(fake, access_log=None)
    await runner.setup()
    await web.TCPSite(runner, "127.0.0.1", 18123).start()
    sys.argv = ["demo", "--llama-state", str(data / "state.bin"), "--uri", os.environ.get("SCRIPT_AGENT_URI", "tcp://127.0.0.1:10506"),
                "--http-host", os.environ.get("SCRIPT_AGENT_HTTP_HOST", "127.0.0.1"),
                "--http-port", os.environ.get("SCRIPT_AGENT_HTTP_PORT", "15006"),
                "--hass-api", "http://127.0.0.1:18123/api", "--provider-config", str(data / "providers.json"),
                "--instructions-dir", str(data / "instructions"), "--overrides", str(data / "overrides.yaml")]
    try:
        await app.main()
    finally:
        await runner.cleanup()


if __name__ == "__main__":
    asyncio.run(demo())

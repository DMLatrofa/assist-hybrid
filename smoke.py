"""Test the demo through its HTTP and Wyoming ports, never execute a command."""
import json
import os
import re
import socket
import sys
import urllib.request

token = sys.stdin.readline().strip()
assert len(token) >= 32
url = "http://127.0.0.1:" + os.getenv("DEMO_WEB_PORT", "15006")
headers = {"Authorization": "Bearer " + token, "Content-Type": "application/json"}


def request(path, data=None):
    body = None if data is None else json.dumps(data).encode()
    req = urllib.request.Request(url + path, data=body, headers=headers)
    with urllib.request.urlopen(req, timeout=10) as response:
        return response.read().decode()


assert json.loads(request("/status"))["model_loaded"]
headers["X-Admin-CSRF"] = re.search('name="admin-csrf" content="([^"]+)"', request("/diagnostics"))[1]
for lang, phrase in (("en", "What time is it?"), ("en", "Turn on the kitchen light"),
                     ("en", "Switch off the cooking area light"), ("en", "What day is it?"),
                     ("it", "Che ore sono?"), ("it", "Accendi cucina"), ("it", "Spegni cucina")):
    plan = json.loads(request("/test/conversation", dict(text=phrase, language=lang, session_id="demo-"+lang)))
    print(phrase, plan["kind"], plan["text"], plan.get("targets"))
    if phrase.startswith("What day"):
        assert "Thursday" in plan["text"] and "2026" in plan["text"]
    elif phrase.startswith("What"):
        assert "12:34" in plan["text"]
    elif phrase.startswith("Che"):
        assert "mezzogiorno e 34" in plan["text"]
    else:
        assert plan["kind"] == "action" and plan["targets"] == ["light.cucina_principale"]
with socket.create_connection(("127.0.0.1", int(os.getenv("DEMO_VOICE_PORT", "10506"))), timeout=5) as conn:
    conn.sendall(b'{"type":"describe","data":{}}\n')
    with conn.makefile("rb") as stream:
        header = json.loads(stream.readline())
        assert header["type"] == "info"
        for key in ("data_length", "payload_length"):
            stream.read(header.get(key, 0))
print("Demo HTTP + Wyoming OK")

"""Local setup only. No shell, Docker socket or network calls to submitted addresses."""
import html
from http.server import BaseHTTPRequestHandler, HTTPServer
import ipaddress
import json
import os
from pathlib import Path
import re
import secrets
import tempfile
import time
from urllib.parse import parse_qs, urlsplit

ROOT = Path(__file__).resolve().parent
ROLES = ("chat", "chat_fallback", "tools", "stt_primary", "stt_fallback")
STT_HOSTS = {"openai": "https://api.openai.com/v1", "deepseek": "https://api.deepseek.com/v1"}
IMAGE = "ghcr.io/dmlatrofa/assist-hybrid:v1.1.1"
MIN_ADMIN_LENGTH = 32


def settings(root):
    path = root / "cpu.env"
    if not path.exists():
        path = root / "cpu.env.example"
    return dict(line.split("=", 1) for line in path.read_text().splitlines()
                if re.fullmatch(r"[A-Z_0-9]+=.*", line))


def local_ip(value):
    try:
        addr = ipaddress.IPv4Address(value)
        if not any(addr in ipaddress.ip_network(net) for net in
                   ("10.0.0.0/8", "192.168.0.0/16", "172.16.0.0/12", "127.0.0.1/32")):
            raise ValueError
        return str(addr)
    except ValueError:
        raise ValueError("Use a private IPv4 address.") from None


def url(value, api=False):
    if not re.fullmatch(r"https?://[a-zA-Z0-9.-]+(?::[0-9]{1,5})?(?:/[a-zA-Z0-9._/-]*)?", value):
        raise ValueError("Use a plain HTTP(S) URL without credentials or query parameters.")
    parsed = urlsplit(value)
    if parsed.port == 0:
        raise ValueError("Invalid port.")
    if parsed.scheme != "https":
        if api:
            raise ValueError("Provider endpoints require HTTPS.")
        if not parsed.hostname.endswith(".local"):
            local_ip(parsed.hostname)
    return value.rstrip("/")


def write_file(path, data):
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as out:
        tmp = Path(out.name)
        try:
            out.write(data + "\n")
            out.flush()
            os.fsync(out.fileno())
            os.replace(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)


def save(root, form):
    cfg = settings(root)
    directory = root / ".deployment"
    if directory.is_symlink() or cfg.get("SCRIPT_AGENT_SECRETS_DIR") != "./.deployment":
        raise ValueError("Setup requires the standard .deployment directory.")
    ha = url(form.get("ha", ""))
    if not ha.endswith("/api"):
        ha += "/api"
    if ha == "http://192.0.2.10:8123/api":
        raise ValueError("Replace the example address with your Home Assistant address.")
    if not form.get("token", "").strip() and (ha != cfg.get("SCRIPT_AGENT_HASS_API") or not (directory / "hass-token").is_file()):
        raise ValueError("Enter a new Home Assistant token for this address.")
    if form.get("token", "").strip() != form.get("token", ""):
        raise ValueError("Check the Home Assistant token.")
    if any(any(c in value for c in "\x00\r\n") or len(value) > 2048 for value in form.values()):
        raise ValueError("Invalid field length or line break.")
    admin = form.get("admin", "")
    admin_file = directory / "admin-token"
    if not admin:
        if not admin_file.is_file():
            raise ValueError("Choose a dashboard password.")
        if len(admin_file.read_text().strip()) < MIN_ADMIN_LENGTH:
            raise ValueError(f"Replace the saved dashboard password with at least {MIN_ADMIN_LENGTH} characters.")
    elif len(admin) < MIN_ADMIN_LENGTH or not admin.isascii() or admin != admin.strip():
        raise ValueError(f"Use at least {MIN_ADMIN_LENGTH} ASCII characters without outer spaces for the dashboard.")
    credentials = directory / "provider-credentials.json"
    values = json.loads(credentials.read_text()) if credentials.is_file() else {}
    for name, endpoint in STT_HOSTS.items():
        key = "stt_" + name
        if form.get("remove_" + key):
            values.pop(key, None)
        elif form.get(key):
            if form[key] != form[key].strip():
                raise ValueError(f"Remove leading or trailing spaces from the {name} speech API key.")
            values[key] = dict(api_key=form[key], endpoint=endpoint)
    for role in ROLES:
        if form.get("remove_" + role):
            values.pop(role, None)
        elif form.get(role) or form.get("url_" + role):
            if not form.get(role):
                raise ValueError("Enter a key when setting a provider URL.")
            if role.startswith("stt_") and form[role] != form[role].strip():
                raise ValueError("Remove leading or trailing spaces from the advanced speech API key.")
            values[role] = dict(api_key=form[role], endpoint=url(form.get("url_" + role, ""), True))
    keys = json.dumps(values)
    if len(keys) >= 32768:
        raise ValueError("Provider credentials too large.")

    def number(field, low=1, high=65535):
        raw = form.get(field, "")
        if not raw.isdecimal() or not low <= int(raw) <= high:
            raise ValueError(f"Check {field} ({low}–{high}).")
        return str(int(raw))

    uid, gid = os.getuid(), os.getgid()
    if not uid or not gid:
        raise ValueError("Use a regular user with Docker access.")
    discovery = form.get("discovery") == "on"
    prebuilt = form.get("image") == "prebuilt"
    plan = form.get("chatgpt") == "on"
    if prebuilt and (plan or any("stt_" + name in values for name in STT_HOSTS)):
        raise ValueError("Choose Build from this checkout for ChatGPT and speech provider keys.")
    cfg["HYBRID_START_CHATGPT"] = str(plan).lower()
    if prebuilt and (uid, gid) != (1000, 1000):
        raise ValueError("Build locally to match the owner of the secret files.")
    keep_speech_libs = cfg.get("SCRIPT_AGENT_WITH_PARAKEET", "true") if (root/"cpu.env").exists() else "false"
    cfg.update(SCRIPT_AGENT_HASS_API=ha, SCRIPT_AGENT_UID=str(uid), SCRIPT_AGENT_GID=str(gid),
               SCRIPT_AGENT_CPU_IMAGE=IMAGE if prebuilt else "assist-hybrid:live-cpu",
               SCRIPT_AGENT_WEB_PORT=number("dashboard", 1024), SCRIPT_AGENT_WYOMING_BIND=local_ip(form.get("bind", "")),
               SCRIPT_AGENT_WYOMING_PORT=number("bridge", 1024), SCRIPT_AGENT_CPUS=number("cpus", 1, 128),
               SCRIPT_AGENT_N_THREADS=number("threads", 1, 128), SCRIPT_AGENT_MEMORY=number("memory", 2, 256)+"g",
               SCRIPT_AGENT_ALLOW_MODEL_DOWNLOAD="true",
               SCRIPT_AGENT_WITH_PARAKEET=keep_speech_libs if form.get("speech") == "text" else "true",
               HYBRID_START_RESTRICTED=str(not discovery).lower(), HYBRID_DISCOVERY=str(discovery).lower())
    mode = form.get("speech")
    if mode not in ("managed", "external", "text"):
        raise ValueError("Select a speech mode.")
    routing = form.get("speech_routing", "keep")
    if routing not in ("keep", "wyoming") or (routing == "wyoming" and mode == "text"):
        raise ValueError("To switch to local Wyoming recognition, select managed or external voice services.")
    cfg.pop("HYBRID_WYOMING_SETUP_ID", None)
    if routing == "wyoming":
        cfg["HYBRID_WYOMING_SETUP_ID"] = secrets.token_hex(16)
    langs = [lang for lang in ("it", "en") if form.get(lang) and mode != "text"]
    if mode != "text" and not langs:
        raise ValueError("Choose at least one language.")
    managed = mode == "managed"
    ports = [cfg["SCRIPT_AGENT_WEB_PORT"], cfg["SCRIPT_AGENT_WYOMING_PORT"]]
    cfg["HYBRID_SPEECH_MODE"] = mode
    cfg["COMPOSE_PROFILES"] = ",".join("voice-"+lang for lang in langs) if managed else ""
    cfg["WYOMING_STT"] = ("tcp://whisper:10300" if managed else
                          "tcp://" + local_ip(form.get("stt", "")) + ":" + number("stt_port") if langs else "")
    for lang, name, prefix in (("en", "ENGLISH", "PIPER_EN"), ("it", "ITALIAN", "PIPER")):
        enabled = lang in langs
        cfg["INSTALL_" + name + "_SPEECH"] = str(enabled).lower()
        cfg[prefix+"_IP"] = ("piper-"+lang if managed else local_ip(form.get("piper_"+lang, ""))) if enabled else ""
        cfg[prefix+"_PORT"] = number("port_"+lang) if enabled and not managed else "10200"
        cfg["HYBRID_TTS_"+lang.upper()] = number("tts_"+lang, 1024)
        if enabled and managed:
            ports.append(cfg["HYBRID_TTS_"+lang.upper()])
    if len(ports) != len(set(ports)):
        raise ValueError("Dashboard, bridge and published voice ports must be different.")

    directory.mkdir(mode=0o700, exist_ok=True)
    directory.chmod(0o700)
    for field, name in (("token", "hass-token"), ("admin", "admin-token")):
        if form.get(field):
            write_file(directory / name, form[field])
    write_file(credentials, keys)
    write_file(root / "cpu.env", "\n".join(f"{key}={value}" for key, value in cfg.items()))


def page(root):
    cfg = settings(root)
    def field(key, label, value="", kind="text"):
        return (f'<label>{label}<input type="{kind}" name="{key}" value="{html.escape(value, quote=True)}" '
                'autocomplete="off"></label>')
    def password(key, label):
        return field(key, label, kind="password")
    def option(value, label, selected):
        return f'<option value="{value}" {"selected" if selected else ""}>{label}</option>'
    def check(key, label, checked=False):
        return f'<label><input type="checkbox" name="{key}" {"checked" if checked else ""}> {label}</label>'
    def get(key, fallback=""):
        return cfg.get("SCRIPT_AGENT_"+key, fallback)
    prebuilt = (os.getuid(), os.getgid()) == (1000, 1000)
    published = prebuilt and ("ghcr.io/" in get("CPU_IMAGE") or not (root/"cpu.env").exists())
    discover = cfg.get("HYBRID_DISCOVERY") == "true" or not (root/"cpu.env").exists()
    mode = cfg.get("HYBRID_SPEECH_MODE", "external" if cfg.get("WYOMING_STT") else "managed")
    speech = urlsplit(cfg.get("WYOMING_STT", ""))
    body = """<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Set up Assist Hybrid</title><style>
body{font:16px/1.5 system-ui;background:#f6f7f9;color:#20242b;margin:32px auto;max-width:740px;padding:0 16px}
h1,h2{letter-spacing:-.03em}h2{font-size:19px;margin:0}section,details{padding:22px;border:1px solid #d9dee7;border-radius:14px;background:white;margin:16px 0}
p{color:#59647a}summary,label{font-weight:600;cursor:pointer}label{display:block;font-size:14px;margin:12px 0}
input:not([type=checkbox]),select,button{box-sizing:border-box;width:100%;padding:11px;border:1px solid #c7cddd;border-radius:8px;font:inherit;margin-top:4px}
button{color:white;background:#6750a4;font-weight:600;cursor:pointer}.pair{display:grid;grid-template-columns:repeat(auto-fit,minmax(180px,1fr));gap:0 14px}
form:not(:has(option[value=managed]:checked)) .managed,form:not(:has(option[value=external]:checked)) .external,form:has(option[value=text]:checked) .languages{display:none}
</style><h1>Set up Assist Hybrid</h1><p>Local installer · Linux CPU</p>
<form method="post" autocomplete="off"><section><h2>1 &nbsp; Connect Home Assistant</h2>
<p>Enter the address reachable from Docker. Leave existing passwords blank to keep them.</p>"""
    body += field("ha","Home Assistant URL",get("HASS_API"))
    body += password("token","Long-lived access token") + password("admin",f"Dashboard password · {MIN_ADMIN_LENGTH}+ characters")
    body += '<div class="pair">'+field("bind","Docker host private IP",get("WYOMING_BIND"))+field("bridge","Wyoming bridge port",get("WYOMING_PORT"))+'</div>'
    body += '<p>127.0.0.1 only accepts local connections. On a separate host use its trusted LAN address. Keep unauthenticated Wyoming ports private.</p></section>'
    body += '<section><h2>Assist discovery</h2>'+check("discovery","Use exposed Home Assistant devices and aliases",discover)
    body += "<p>Exposed lights, climate controls, supported sensors, lists and named scripts become available without individual selection. Existing manual profiles keep their limits. Discovery works with the published image and local builds.</p></section>"
    body += '<section><h2>2 &nbsp; Voice services</h2><select aria-label="Speech mode" name="speech">'
    body += "".join(option(k, v, k == mode) for k,v in (("managed","Start Whisper and Piper with Docker"),
                     ("external","Use existing Wyoming servers"),("text","Skip speech installation")))
    body += '</select><div class="languages pair">'
    for lang, name, prefix, port in (("it","Italian","PIPER","10226"),("en","English","PIPER_EN","10227")):
        body += "<div>"+check(lang,name,not (root/"cpu.env").exists() or cfg.get("INSTALL_"+name.upper()+"_SPEECH")=="true")
        body += '<div class="managed">'+field("tts_"+lang,"Published Piper port",cfg.get("HYBRID_TTS_"+lang.upper(),port))+'</div>'
        body += '<div class="external">'+field("piper_"+lang,"Piper IP",cfg.get(prefix+"_IP",""))+field("port_"+lang,"Piper port",cfg.get(prefix+"_PORT","10200"))+'</div></div>'
    body += '</div><div class="external pair">'+field("stt","Wyoming STT IP",speech.hostname or "")+field("stt_port","STT port",str(speech.port or 10300))+'</div>'
    body += ('<label>Speech recognition routing<select name="speech_routing">'
             '<option value="keep">Keep saved recognition engine and fallback</option>'
             '<option value="wyoming">Switch to local Wyoming recognition</option></select></label>'
             '<p>Keeping saved settings leaves any speech APIs active. If you already use Wyoming, setup applies the selected '
             'local address. A new voice installation uses Wyoming. Switching to Wyoming requires managed or external voice '
             'services and disables any speech API fallback.</p>'
             '<p>Speech setup downloads Parakeet and Vosk for Wyoming. Managed services download voices and a '
             'multilingual Whisper model. Skipping speech installation keeps installed models.</p></section>')
    body += '<section><h2>Conversation and script tools</h2>'
    body += check("chatgpt", "Start a new installation with ChatGPT instead of Gemma", cfg.get("HYBRID_START_CHATGPT") == "true")
    body += ('<p>Choose Build from this checkout. For a small host, skip speech installation and choose an STT API in Settings. '
             'Existing profiles are preserved.</p><p>New ChatGPT tool profiles use Hybrid improved. After sign-in, an eligible '
             'home request that the usual routing cannot resolve can send the allowed home catalog to ChatGPT. '
             'Choose Standard in dashboard Settings to disable sharing through this planner.</p></section>')
    body += '<section><h2>3 &nbsp; Container</h2><select name="image" aria-label="Docker image">'
    if prebuilt:
        body += option("prebuilt","Use the published CPU image",published)
    body += option("build","Build from this checkout",not published)+'</select><div class="pair">'
    body += field("dashboard","Local dashboard port",get("WEB_PORT"))+field("cpus","CPU limit",get("CPUS"))
    body += field("threads","Model threads",get("N_THREADS"))+field("memory","Memory limit (GiB)",get("MEMORY").rstrip("g"))+'</div></section>'
    body += '<section><h2>Optional speech API keys</h2><p>Choose Build from this checkout. Save one or both keys here, then select the primary and fallback in dashboard Settings. Each key works only with its own speech provider. Blank fields keep saved keys.</p>'
    for name, title in (("openai", "OpenAI GPT-Transcribe"), ("deepseek", "DeepSeek ASR")):
        body += password("stt_"+name, title+" API key") + check("remove_stt_"+name, "Remove saved "+title+" key")
    body += '</section><details><summary>Advanced provider keys</summary><p>Leave both fields empty to keep a key. Match each URL to the provider in Settings. A matching role key takes priority over a speech provider key.</p>'
    for role in ROLES:
        body += "<h3>"+role.replace("_", " ").title()+"</h3>"+field("url_"+role,"HTTPS endpoint")+password(role,"API key")+check("remove_"+role,"Remove saved key")
    return body+'</details><p>Saving updates local files. Start or recreate the containers separately with <code>./hybrid up</code>.</p><button>Save configuration</button></form></html>'


def serve():
    os.umask(0o077)
    secret = "/" + secrets.token_urlsafe(32)
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def respond(self, code, body):
            data = body.encode()
            self.send_response(code)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Referrer-Policy", "same-origin")
            self.send_header("Content-Security-Policy", "default-src 'none'; style-src 'unsafe-inline'; frame-ancestors 'none'; form-action 'self'; base-uri 'none'")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def allowed(self):
            return self.path == secret and self.headers.get("Host") == "127.0.0.1:15025"

        def do_GET(self):
            if not self.allowed():
                return self.respond(404, "Invalid setup link.")
            self.respond(200, page(ROOT))

        def do_POST(self):
            if not self.allowed() or self.headers.get("Origin") != "http://127.0.0.1:15025":
                return self.respond(403, "Invalid setup origin.")
            try:
                size = int(self.headers.get("Content-Length", 0))
                if not 0 < size <= 65536 or self.headers.get_content_type() != "application/x-www-form-urlencoded":
                    raise ValueError("Invalid form.")
                raw = parse_qs(self.rfile.read(size).decode(), keep_blank_values=True, max_num_fields=64)
                if any(len(v) != 1 for v in raw.values()):
                    raise ValueError("Duplicate field.")
                save(ROOT, {key: value[0] for key, value in raw.items()})
            except ValueError as exc:
                return self.respond(400, html.escape(str(exc))+"<p>Go back to review the form.</p>")
            except OSError:
                return self.respond(500, "Could not save local files. Check directory permissions.")
            self.server.saved = True
            speech = ("Setup requested local Wyoming recognition without a speech API fallback."
                      if raw.get("speech_routing") == ["wyoming"] else "Any saved speech APIs remain active.")
            self.respond(200, "<h1>Configuration saved</h1>" + f"<p>{speech}</p>"
                         "<p>Run <code>./hybrid up</code> in the checkout, then check speech routing in dashboard Settings.</p>")
    with HTTPServer(("127.0.0.1", 15025), Handler) as server:
        server.timeout = 2
        server.saved = False
        deadline = time.monotonic() + 900
        print("Open http://127.0.0.1:15025" + secret + " (valid for 15 minutes)", flush=True)
        while not server.saved and time.monotonic() < deadline:
            server.handle_request()


if __name__ == "__main__":
    serve()

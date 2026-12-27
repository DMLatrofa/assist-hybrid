"""Shared access policy for the administrative interface and its API."""

import hmac
import ipaddress
import os
import re
import secrets
from pathlib import Path
from urllib.parse import urlsplit

from flask import g, jsonify, request
from werkzeug.middleware.proxy_fix import ProxyFix

from stt import MAX_AUDIO

SUPERVISOR_IP = "172.30.32.2"
INGRESS_PATH = re.compile(r"/api/hassio_ingress/[A-Za-z0-9_-]+")
MAX_ADMIN_BODY = 256 * 1024


def read_secret(name: str, fallback: str = "", *, default_file: Path | None = None) -> str:
    """Use a mounted file when configured, otherwise use the legacy variable."""
    filename = os.environ.get(name + "_FILE")
    if not filename and (name in os.environ or default_file is None):
        return os.environ.get(name, fallback)
    if not filename and not default_file.exists():
        return fallback
    try:
        with Path(filename or default_file).open(encoding="utf-8") as source:
            value = source.read(8193).strip()
    except (OSError, UnicodeError):
        raise ValueError(f"Cannot read {name}_FILE") from None
    if not value or len(value) > 8192 or any(c in value for c in "\r\n\0"):
        raise ValueError(f"Invalid {name}_FILE")
    return value


def admin_token_for(provider_path: Path) -> str:
    """Support existing containers with a private data mount and fixed arguments."""
    return read_secret("SCRIPT_AGENT_ADMIN_TOKEN", default_file=provider_path.with_name("admin-token"))


def trusted_ingress(environ):
    if environ.get("REMOTE_ADDR") != SUPERVISOR_IP:
        return ""
    prefix = environ.get("HTTP_X_FORWARDED_PREFIX") or environ.get("HTTP_X_INGRESS_PATH", "")
    return prefix if INGRESS_PATH.fullmatch(prefix) else ""


class IngressPrefixMiddleware:
    """Honor forwarded host, scheme and prefix only from Supervisor ingress."""

    def __init__(self, app):
        self.app = app
        self.proxied_app = ProxyFix(app, x_proto=1, x_host=1)

    def __call__(self, environ, start_response):
        prefix = trusted_ingress(environ)
        if not prefix:
            return self.app(environ, start_response)
        environ["SCRIPT_NAME"] = prefix
        path = environ.get("PATH_INFO", "")
        if path == prefix or path.startswith(prefix + "/"):
            environ["PATH_INFO"] = path[len(prefix):] or "/"
        return self.proxied_app(environ, start_response)


def _loopback():
    try:
        peer = ipaddress.ip_address(request.remote_addr or "")
        host = urlsplit("//" + request.host).hostname
        return peer.is_loopback and host in ("localhost", "127.0.0.1", "::1")
    except ValueError:
        return False


def _origin(value):
    try:
        parsed = urlsplit(value)
        if (parsed.scheme in ("http", "https") and parsed.hostname
                and parsed.username is None and not parsed.path
                and not parsed.query and not parsed.fragment):
            port = parsed.port or (443 if parsed.scheme == "https" else 80)
            return parsed.scheme, parsed.hostname, port
    except ValueError:
        pass
    return None


def install_admin_security(app, token):
    """Keep liveness public and authenticate every other application request."""
    if token and len(token) < 32:
        raise ValueError("SCRIPT_AGENT_ADMIN_TOKEN must be at least 32 characters")
    origin_setting = os.environ.get("SCRIPT_AGENT_ADMIN_ORIGIN", "")
    configured_origin = _origin(origin_setting)
    if origin_setting and not configured_origin:
        raise ValueError("SCRIPT_AGENT_ADMIN_ORIGIN must be an HTTP(S) origin")
    csrf = secrets.token_urlsafe(32)
    app.wsgi_app = IngressPrefixMiddleware(app.wsgi_app)

    @app.before_request
    def authorize():
        g.admin_nonce = secrets.token_urlsafe(24)
        if request.endpoint == "health" and request.method in ("GET", "HEAD"):
            return None
        ingress = trusted_ingress(request.environ)
        auth = request.authorization
        supplied = ""
        if auth and auth.type == "basic":
            supplied = auth.password or ""
        elif auth and auth.type == "bearer":
            supplied = auth.token or ""
        authenticated = bool(token and hmac.compare_digest(supplied.encode(), token.encode()))
        # Audio and transcripts require an explicit credential even over a local tunnel.
        private_audio = request.endpoint in {"audio_debug", "audio_debug_clip"}
        if not (ingress or authenticated or (not private_audio and _loopback())):
            return (jsonify(error="Administrator authentication required"), 401,
                    {"WWW-Authenticate": 'Basic realm="Script Agent", charset="UTF-8"'})
        g.admin_authorized = True
        if request.method in ("GET", "HEAD", "OPTIONS"):
            return None
        site = request.headers.get("Sec-Fetch-Site")
        origin_header = request.headers.get("Origin")
        if site == "cross-site":
            return jsonify(error="Request origin forbidden"), 403
        if origin_header is not None:
            origin = _origin(origin_header)
            own_origin = _origin(f"{request.scheme}://{request.host}")
            if not origin or not (origin == own_origin or origin == configured_origin
                                  or (ingress and site == "same-origin")):
                return jsonify(error="Request origin forbidden"), 403
        if not hmac.compare_digest(request.headers.get("X-Admin-CSRF", "").encode(), csrf.encode()):
            return jsonify(error="CSRF token required"), 403
        request.max_content_length = (2 * MAX_AUDIO + 65536 if request.endpoint == "test_stt"
                                      else MAX_ADMIN_BODY)
        if (request.content_length or 0) > request.max_content_length:
            return jsonify(error="Request too large"), 413
        if request.is_json and not isinstance(request.get_json(silent=True), dict):
            return jsonify(error="A JSON object is required"), 400
        return None

    @app.context_processor
    def admin_page_values():
        return {"csrf": csrf, "admin_nonce": g.admin_nonce}

    @app.after_request
    def protect_response(response):
        response.headers["Cache-Control"] = "no-store"
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = ("no-referrer" if request.endpoint == "chatgpt_callback"
                                               else "same-origin")
        response.headers["Content-Security-Policy"] = (
            f"default-src 'self'; script-src 'nonce-{g.admin_nonce}'; "
            "style-src 'self' 'unsafe-inline'; frame-ancestors 'self'; "
            "form-action 'self'; base-uri 'none'; object-src 'none'"
        )
        if getattr(g, "admin_authorized", False) and request.method in ("GET", "HEAD"):
            response.headers["X-Admin-CSRF"] = csrf
        return response

"""Authenticated loopback pairing for the optional ChatGPT provider."""
import secrets
from urllib.parse import urlsplit

from flask import jsonify, redirect, request, url_for
import httpx
import jwt

from providers import ProviderError


def install(app, plan):
    cookie = "hybrid_chatgpt_binding"
    failures = (ValueError, KeyError, TypeError, OSError, AttributeError, jwt.PyJWTError,
                ProviderError, httpx.HTTPError)

    def callback():
        host = urlsplit(request.host_url)
        if (host.scheme != "http" or host.hostname != "127.0.0.1" or request.script_root
                or host.username is not None or not host.port):
            raise ValueError()
        return f"http://127.0.0.1:{host.port}/auth/callback"

    @app.route("/settings/chatgpt", methods=["GET", "POST"])
    def chatgpt_settings():
        try:
            if request.method == "GET":
                return jsonify(plan.status())
            action = (request.get_json(silent=True) or {}).get("action")
            if action in ("connect", "enable-plan"):
                try:
                    uri = callback()
                except ValueError:
                    return jsonify(error="Use http://127.0.0.1:PORT via the dashboard or an SSH tunnel."), 400
                binding = secrets.token_urlsafe(32)
                result = jsonify(url=plan.start(uri, binding, reconsent=action == "enable-plan"))
                result.set_cookie(cookie, binding, max_age=300, httponly=True, samesite="Lax",
                                  path="/auth/callback")
                return result
            if action == "disconnect":
                return jsonify(revoked=plan.sign_out(), **plan.status())
            if action == "models":
                plan.models()
                return jsonify(plan.status())
            if action == "resume":
                plan.resume()
                return jsonify(plan.status())
            return jsonify(error="Unknown ChatGPT action."), 400
        except failures:
            return jsonify(error="Check ChatGPT sign-in, plan access and network connection."), 400

    @app.get("/auth/callback")
    def chatgpt_callback():
        if request.method != "GET":
            return "", 405
        outcome = "error"
        try:
            if all(len(request.args.getlist(k)) == 1 for k in request.args):
                outcome = plan.finish(request.args, callback(), request.cookies.get(cookie, ""))
                if outcome in ("welcome", "connected"):
                    try:
                        plan.models()
                    except failures:
                        pass  # The dashboard can retry model discovery without a new login.
        except failures:
            pass
        result = redirect(url_for("settings_page") + "#chatgpt-" + outcome, code=303)
        if outcome != "error":
            result.delete_cookie(cookie, path="/auth/callback")
        return result

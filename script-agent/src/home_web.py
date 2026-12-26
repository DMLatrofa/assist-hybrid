"""Admin-only catalog and preview. No service execution endpoint."""
import asyncio
import secrets

import automatic_home as auto
from flask import redirect, url_for, jsonify, render_template, request
import home_profile as profile
import profile_commands


def install(app, state):
    epoch = secrets.token_hex(12)

    def version():
        return f"{epoch}-{state.configuration_revision}"

    @app.context_processor
    def profile_mode():
        active = getattr(state, "home_profile", {})
        return {"profile_active": active.get("active", False), "discovered": active.get("automatic", False)}

    @app.get("/house")
    def house():
        if getattr(state, "auto_scripts", False):
            return redirect(url_for("alias_page") + "#rooms-settings")
        if state.home_profile.get("automatic"):
            return render_template("discovery.html")
        return render_template("house.html")

    @app.get("/house/config")
    def house_config():
        try:
            revision = version()
            info = asyncio.run(state.hass.get_home_info())
            if getattr(state, "auto_scripts", False):
                return jsonify(error="Use the script exceptions page."), 409
            if state.home_profile.get("automatic"):
                if revision != version() or auto.fingerprint(info) != auto.fingerprint(state.hass_info):
                    return jsonify(error="Assist changed. Wait for synchronization and refresh."), 409
                rows = [dict(r, pin=auto.pin(r)) for r in profile.catalog(info).values()]
                return jsonify(revision=revision, catalog=rows, profile=state.home_profile, rules=state.auto_exceptions)
            rows = [dict(r, identity=profile.identity(r)) for r in profile.catalog(info).values()]
            if revision != version():
                return jsonify(error="Reload the catalog."), 409
            return jsonify(revision=revision, catalog=rows, profile=state.home_profile)
        except Exception:
            return jsonify(error="Cannot load the Assist catalog. Check the Home Assistant connection."), 503

    @app.post("/house/<operation>")
    def house_edit(operation):
        from conversation import ConversationCoordinator
        if operation not in ("save", "preview"):
            return jsonify(error="Unknown operation."), 404
        body = request.get_json()
        if getattr(state, "auto_scripts", False) or not isinstance(body, dict):
            return jsonify(error="Use the current configuration page."), 409
        if body.get("revision") != version():
            return jsonify(error="Configuration changed. Reload the page."), 409
        try:
            info = asyncio.run(state.hass.get_home_info())
            if state.home_profile.get("automatic"):
                if auto.fingerprint(info) != auto.fingerprint(state.hass_info):
                    return jsonify(error="Assist changed. Wait for synchronization and refresh."), 409
                if operation == "preview" and "id" not in body:
                    draft = state.home_profile
                else:
                    rules, draft = auto.exception(state, info, body)
            else:
                draft = profile.prepare(body, info)
            if operation == "preview":
                text, lang = body.get("text"), body.get("language")
                if not isinstance(text, str) or not 1 <= len(text) <= 500 or lang not in ("it", "en"):
                    raise ValueError("Choose a language and enter a short command.")
                coord = ConversationCoordinator(state)
                plan = asyncio.run(profile_commands.run(coord, draft, text, lang, coord._snapshot(), True))
                if body.get("revision") != version():
                    return jsonify(error="Configuration changed. Reload the page."), 409
                return jsonify(message=plan.text, kind=plan.kind, preview=getattr(plan, "preview", []))
            if body.get("confirm") is not True:
                raise ValueError("Review and confirm the selection.")
            with state.configuration_lock:
                if body.get("revision") != version() or state.model_rebuilding.is_set():
                    return jsonify(error="Configuration changed. Reload the page."), 409
                if draft.get("automatic"):
                    profile.write_json(state.provider_path.with_name(auto.FILE), rules)
                    state.auto_exceptions = rules
                else:
                    profile.save(state.provider_path.with_name(profile.FILE), draft)
                state.home_profile = draft
                state.configuration_revision += 1
                return jsonify(revision=version())
        except ValueError as exc:
            return jsonify(error=str(exc)), 400
        except Exception:
            return jsonify(error="Unable to update the profile. Check the connection and data volume."), 503

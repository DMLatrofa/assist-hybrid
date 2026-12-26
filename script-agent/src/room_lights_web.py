"""Local-only primary light edits using the Alias admin session and CSRF policy."""
import copy

from flask import jsonify

import alias_admin
import overrides
import room_lights


def _identity(state, preview):
    """Keep HA device identities, group members and exposure on the server."""
    catalog = alias_admin.catalog(state)
    keys = {preview["target"], preview["previous_target"]} - {None}
    for key in tuple(keys):
        keys.update(alias_admin.scope(catalog, (alias_admin.ENTITY, key)))
    return alias_admin.digest([catalog.get((alias_admin.ENTITY, key)) for key in sorted(keys)])


def install(app, state, body, run, fetch):
    proposals = alias_admin.Tickets(ttl=300)
    contexts = alias_admin.Tickets(ttl=300)

    def error(text, code=400):
        return jsonify(error=text), code

    def current(data):
        return (type(data.get("revision")) is int
                and data["revision"] == state.configuration_revision
                and not state.model_rebuilding.is_set())

    def preview(data, change, message="Review the commands before saving."):
        proposal = room_lights.proposal(state, change)
        if not current(data):
            return error("Settings changed. Ricarica la pagina.", 409)
        token = proposals.put({"revision": data["revision"], "change": change, "preview": proposal,
                               "identity": _identity(state, proposal)})
        return jsonify(message=message, preview=proposal, token=token)

    @app.get("/alias/rooms")
    def room_preferences():
        return jsonify(room_lights.view(state))

    @app.post("/alias/rooms/propose")
    def room_propose():
        data = body()
        if not current(data):
            return error("Settings changed. Ricarica la pagina.", 409)
        try:
            return preview(data, data)
        except ValueError as exc:
            return error(str(exc))

    @app.post("/alias/rooms/chat")
    def room_chat():
        import room_lights_chat

        data = body()
        if not current(data):
            return error("Settings changed. Ricarica la pagina.", 409)
        text = data.get("text")
        if not isinstance(text, str) or not text.strip() or len(text) > 500:
            return error("Enter 1 to 500 characters.")
        pending = None
        if data.get("context"):
            item = contexts.take(data["context"])
            if not item or not current(item):
                return error("Clarification expired. Repeat the request.", 409)
            pending = item["pending"]
        try:
            result = room_lights_chat.parse(text, room_lights.view(state)["rooms"], pending)
            if "change" in result:
                return preview(data, result["change"], result["message"])
            answer = {"message": result["message"]}
            if "pending" in result:
                answer["context"] = contexts.put({"revision": data["revision"], "pending": result["pending"]})
            return jsonify(answer)
        except ValueError as exc:
            return error(str(exc))

    @app.post("/alias/rooms/cancel")
    def room_cancel():
        data = body()
        proposals.take(data.get("token"))
        contexts.take(data.get("context"))
        return jsonify(ok=True)

    @app.post("/alias/rooms/confirm")
    def room_confirm():
        data = body()
        if data.get("consent") is not True:
            return error("Confirm the change explicitly.")
        if state.overrides_path is None:
            return error("Local storage is unavailable.")
        if not state.reload_lock.acquire(blocking=False):
            return error("Settings are busy. Riprova.", 409)
        try:
            item = proposals.take(data.get("token"))
            if not item or not current(item):
                return error("Preview expired. Reload the page.", 409)
            # Recheck both the running selectors and the live HA registry.
            # Do not publish a new tool catalog or trigger a model rebuild.
            fresh, tools = run(fetch(state, state.overrides.names))
            check = copy.copy(state)
            check.set_home_info(fresh)
            state.overrides.scripts.configure_actions(tools)
            check.set_targeted(state.overrides.scripts.select(tools))
            for source in (state, check):
                if (room_lights.proposal(source, item["change"]) != item["preview"]
                        or _identity(source, item["preview"]) != item["identity"]):
                    return error("Settings changed. Preview again.", 409)
            candidate = room_lights.candidate(state, item["preview"])
            with state.configuration_lock:
                if not current(item):
                    return error("Settings changed. Ripeti l’anteprima.", 409)
                overrides.save(state.overrides_path, candidate)
                state.overrides = candidate
                state.configuration_revision += 1
                if getattr(state, "auto_scripts", False):
                    from action_validation import index_assist
                    index_assist(state)
            return jsonify(message="Preferences saved. Your commands are ready.",
                           room_lights=room_lights.view(state))
        except ValueError:
            return error("Room or device changed. Check the catalog.", 409)
        except Exception:
            return error("Failed to save. Check the connection and try again.", 502)
        finally:
            state.reload_lock.release()

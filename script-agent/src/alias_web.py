"""Flask routes for administrative alias setup. No route executes without a fresh consent token."""
import asyncio
import copy
import concurrent.futures
import re
import time
import secrets

from flask import jsonify, render_template, request

import alias_admin as aa
import room_lights
import room_lights_web
from providers import ProviderError


OBSERVATION_SECONDS = 8


def observed_change(ids, before, after):
    """Require usable changes for every member, with consistent on/off direction."""
    if not ids or any(k not in before or k not in after or
                      before[k] in (None, "unknown", "unavailable") or
                      after[k] in (None, "unknown", "unavailable") or
                      before[k] == after[k] for k in ids):
        return False
    transitions = {(before[k], after[k]) for k in ids}
    if any(a in ("on", "off") or b in ("on", "off") for a, b in transitions):
        return len(transitions) == 1 and transitions <= {("off", "on"), ("on", "off")}
    return True


def install(app, state, apply_candidate):
    proposals, undo, tests, results, restorations = (aa.Tickets() for _ in range(5))

    def run(coro):
        if state.loop and state.loop.is_running():
            future = asyncio.run_coroutine_threadsafe(coro, state.loop)
            try:
                return future.result(timeout=60)
            except concurrent.futures.TimeoutError:
                future.cancel()
                raise
        if state.loop is not None:
            coro.close()
            raise RuntimeError("Event loop unavailable.")
        async def isolated():
            # Keep the loop responsive while a model executor finishes.
            task = asyncio.create_task(coro)
            while not task.done():
                await asyncio.wait({task}, timeout=0.01)
            return task.result()
        return asyncio.run(isolated())

    def body():
        value = request.get_json(silent=True)
        return value if isinstance(value, dict) else {}

    def error(message, code=400):
        return jsonify({"error": message}), code

    def snapshot():
        return aa.catalog(state)

    def persist(candidate):
        if state.overrides_path is None:
            raise ValueError("Save path is missing.")
        apply_candidate(state, state.hass_info,
                        aa.rebuild_tools(state.hass_info, state.all_tools, candidate.names), candidate)

    room_lights_web.install(app, state, body, run, _fetch)

    @app.get("/alias/discovery")
    def discovery_status():
        checked = getattr(state, "discovery_checked", None)
        return jsonify(active=bool(getattr(state, "auto_scripts", False) or
                                   getattr(state, "home_profile", {}).get("automatic")),
                       seconds_since_check=int(time.monotonic() - checked) if checked is not None else None,
                       failures=getattr(state, "discovery_failures", 0),
                       revision=state.configuration_revision)

    @app.route("/alias", methods=["GET"])
    def alias_page():
        rows = []
        catalog = snapshot()
        for key, row in sorted(catalog.items()):
            names = aa.names_for(state, row)
            rows.append({**row, "current": names, "verification": {
                name: aa.verification(state, catalog, key, name) for name in names}})
        router = getattr(state, "chat_router", None)
        return render_template("alias.html", auto_scripts=getattr(state, "auto_scripts", False),
                               rows=rows, room_lights=room_lights.view(state),
                               chat_available=bool(router and router.primary and
                                                   getattr(state, "alias_chat_scope", None) != frozenset()),
                               limited_catalog=getattr(state, "alias_chat_scope", None) is not None,
                               can_save=state.overrides_path is not None)

    @app.route("/alias/catalog", methods=["GET"])
    def alias_catalog():
        rows = snapshot()
        kind, key = request.args.get("kind"), request.args.get("id")
        if kind and key:
            row = rows.get((kind, key))
            if not row:
                return error("Unknown target.", 404)
            current = aa.names_for(state, row)
            return jsonify({**row, "current": current, "verification": {
                n: aa.verification(state, rows, (kind, key), n) for n in current}})
        return jsonify(aa.search(rows, request.args.get("q", "")[:200]))

    @app.route("/alias/propose", methods=["POST"])
    def alias_propose():
        try:
            proposal = aa.make_proposal(state, body().get("changes"))
            return jsonify({"proposal": proposal, "token": proposals.put(proposal)})
        except (ValueError, TypeError) as err:
            return error(str(err))

    @app.route("/alias/chat", methods=["POST"])
    def alias_chat():
        router = getattr(state, "chat_router", None)
        if not router or not router.primary or getattr(state, "alias_chat_scope", None) == frozenset():
            return error("No conversation provider configured.", 503)
        data = body()
        text = data.get("text")
        if not isinstance(text, str) or not text.strip() or len(text) > 2000:
            return error("Invalid message.")
        history = data.get("history", [])
        if not isinstance(history, list) or not all(isinstance(t, dict) for t in history):
            return error("Invalid history.")
        try:
            message, proposal = aa.admin_chat(state, router.primary, text, history[-6:])
            response = {"message": message}
            if proposal:
                response.update(proposal=proposal, token=proposals.put(proposal))
            return jsonify(response)
        except (ProviderError, ValueError, TypeError):
            return error("Provider unavailable or invalid proposal.", 502)

    @app.route("/alias/cancel", methods=["POST"])
    def alias_cancel():
        proposals.take(body().get("token"))
        return jsonify({"ok": True})

    @app.route("/alias/confirm", methods=["POST"])
    def alias_confirm():
        data = body()
        if data.get("consent") is not True:
            return error("Explicit confirmation required.")
        proposal = proposals.take(data.get("token"))
        if not proposal:
            return error("Proposal expired.", 409)
        if any(c["collisions"] for c in proposal["changes"]):
            return error("Resolve conflicts before saving.", 409)
        if not state.reload_lock.acquire(blocking=False):
            return error("Settings are busy.", 409)
        try:
            if not aa.current_proposal(state, proposal):
                return error("Stale proposal. Search again.", 409)
            if state.overrides_path is None:
                return error("Local storage is unavailable.")
            candidate = copy.deepcopy(state.overrides)
            previous = {}
            for c in proposal["changes"]:
                kind, key = c["kind"], c["id"]
                previous[(kind, key)] = copy.deepcopy(
                    candidate.names.device.get(key) if kind == aa.DEVICE
                    else candidate.names.by_kind.get(kind, {}).get(key))
            shared = []
            for change in proposal["changes"]:
                kind, key = change["kind"], change["id"]
                if change["destination"] == "agent":
                    restored = proposal.get("_restore", {})
                    if (kind, key) in restored:
                        old = restored[(kind, key)]
                        if old is None:
                            if kind == aa.DEVICE:
                                candidate.names.device.pop(key, None)
                            else:
                                candidate.names.clear(kind, key)
                        else:
                            aa.set_local(candidate, kind, key, old)
                    else:
                        aa.set_local(candidate, kind, key, change["after"])
                else:
                    shared.append(change)
                    # Explicit shared names supersede a local override for this target.
                    candidate.names.clear(kind, key)
                    restored = proposal.get("_restore", {})
                    if (kind, key) in restored and restored[(kind, key)] is not None:
                        aa.set_local(candidate, kind, key, restored[(kind, key)])
            if shared:
                # Re-read before writing to detect changes outside this process.
                fresh, _ = run(_fetch(state, candidate.names))
                check = copy.copy(state)
                check.hass_info = fresh
                if not aa.current_proposal(check, proposal):
                    return error("Home Assistant registry changed. Search again.", 409)
                written = []
                try:
                    for change in shared:
                        run(state.hass.set_registry_aliases(change["kind"], change["id"],
                                                           change["after"][1:]))
                        written.append(change)
                except Exception:
                    # Best effort rollback of already acknowledged registry writes.
                    for change in reversed(written):
                        try:
                            run(state.hass.set_registry_aliases(change["kind"], change["id"],
                                                               change["registry_before"][1:]))
                        except Exception:
                            pass
                    raise
                fresh, tools = run(_fetch(state, candidate.names))
                fresh_rows = aa.catalog(type("Snapshot", (), {"hass_info": fresh})())
                for change in shared:
                    actual = fresh_rows.get((change["kind"], change["id"]), {}).get("names")
                    if actual != change["after"]:
                        return error("Home Assistant did not confirm every alias. Reload the catalog.", 502)
                apply_candidate(state, fresh, aa.rebuild_tools(fresh, tools, candidate.names), candidate)
            else:
                persist(candidate)
            # Undo is guarded by the new revision and changes only the affected targets.
            undo_token = undo.put({"revision": state.configuration_revision,
                                   "changes": proposal["changes"], "previous": previous})
            return jsonify({"ok": True, "undo_token": undo_token,
                            "targets": [{"kind": c["kind"], "id": c["id"],
                                         "alias": c["after"][0]} for c in proposal["changes"]]})
        except Exception:
            return error("Save incomplete. Check the registry and reload.", 502)
        finally:
            state.reload_lock.release()

    @app.route("/alias/undo", methods=["POST"])
    def alias_undo():
        data = body()
        if data.get("consent") is not True:
            return error("Explicit confirmation required.")
        item = undo.take(data.get("token"))
        if not item or item["revision"] != state.configuration_revision:
            return error("Restore expired or settings changed.", 409)
        changes = [{"kind": c["kind"], "id": c["id"], "names": (
                        c["registry_before"] if c["destination"] == "ha" else c["before"]),
                    "destination": c["destination"]} for c in item["changes"]]
        try:
            proposal = aa.make_proposal(state, changes)
            proposal["_restore"] = item["previous"]
            token = proposals.put(proposal)
            return jsonify({"proposal": {k: v for k, v in proposal.items() if k != "_restore"}, "token": token})
        except ValueError as err:
            return error(str(err))

    @app.route("/alias/test/preview", methods=["POST"])
    def alias_test_preview():
        data = body()
        restoration = None
        if "restore_token" in data:
            if data.keys() != {"restore_token"}:
                return error("Use only the restore token.")
            restoration = restorations.take(data["restore_token"])
            if not restoration:
                return error("Restore expired.", 409)
            key, alias = restoration["key"], restoration["alias"]
            verb = {"spegnere": "spegni", "accendere": "accendi"}[restoration["direction"]]
            command = f"{verb} {alias}"
        else:
            if not isinstance(data.get("kind"), str) or not isinstance(data.get("id"), str):
                return error("Invalid target.")
            key = (data["kind"], data["id"])
            alias, command = data.get("alias"), data.get("command")
        revision = state.configuration_revision
        rows = snapshot()
        if (key not in rows or (key[0] == aa.ENTITY and key[1] not in state.hass_info.entities)
                or not isinstance(alias, str) or
                alias not in aa.names_for(state, rows[key]) or
                not isinstance(command, str) or not 1 <= len(command) <= 500 or
                not re.search(r"(?<!\w)" + re.escape(alias) + r"(?!\w)", command, re.I)):
            return error("Invalid alias or command.", 409 if restoration else 400)
        fingerprint = aa.fingerprint(state, rows, key)
        if restoration and (restoration["revision"] != revision or
                            restoration["fingerprint"] != fingerprint):
            return error("Settings changed.", 409)
        try:
            from conversation import ConversationCoordinator
            coordinator = ConversationCoordinator(state)
            plan = run(coordinator.plan("alias-preview-" + secrets.token_urlsafe(16), command, "it"))
            members = aa.scope(rows, key)
            allowed = {key[1]}
            if key[0] == aa.DEVICE:
                allowed = {m for m in members if m in state.hass_info.entities}
            targets = set(plan.targets)
            # One script call for a logical group, never one call per member.
            valid = (plan.kind == "action" and not getattr(plan, "_following_read", None)
                     and len(plan.calls) == 1 and targets and
                     (targets == allowed or (members and targets == set(members))))
            if not valid:
                return error("The command does not resolve uniquely to the expected target.", 409)
            action = [{"script": c.script_id, "variables": c.variables} for c in plan.calls]
            ids = sorted(set([key[1]] if key[0] == aa.ENTITY else []) | {
                m for m in members if (aa.ENTITY, m) in rows})
            if not ids:
                return error("No observable entities.", 409)
            if restoration and ids != sorted(restoration["expected_states"]):
                return error("Observable entities changed.", 409)
            item = {"key": key, "alias": alias, "command": command, "action": action,
                    "ids": ids, "fingerprint": fingerprint, "revision": revision}
            if restoration:
                item["restoration"] = restoration
            return jsonify({"target": key, "command": command, "action": action,
                            "members": members, "observed": ids, "token": tests.put(item)})
        except Exception:
            return error("Preview unavailable.", 502)

    @app.route("/alias/test/skip", methods=["POST"])
    def alias_test_skip():
        item = tests.take(body().get("token"))
        if not item:
            return error("Test expired.", 409)
        if not state.reload_lock.acquire(blocking=False):
            return error("Settings are busy.", 409)
        try:
            key, rows = item["key"], snapshot()
            if key not in rows or item["fingerprint"] != aa.fingerprint(state, rows, key):
                return error("Settings changed.", 409)
            if restoration := item.get("restoration"):
                return jsonify({"status": restoration["status"]})
            candidate = copy.deepcopy(state.overrides)
            aa.record_verification(state, candidate, rows, key, item["alias"], aa.PENDING)
            persist(candidate)
            return jsonify({"status": aa.PENDING})
        finally:
            state.reload_lock.release()

    @app.route("/alias/test/run", methods=["POST"])
    def alias_test_run():
        data = body()
        if data.get("consent") is not True:
            return error("Please approve the live test first.")
        item = tests.take(data.get("token"))
        if not item:
            return error("Test expired.", 409)
        key = item["key"]
        rows = snapshot()
        if (key not in rows or item["revision"] != state.configuration_revision or
                item["fingerprint"] != aa.fingerprint(state, rows, key)):
            return error("Settings changed.", 409)
        try:
            from conversation import ConversationCoordinator
            fresh = run(state.hass.get_home_info())
            check = copy.copy(state)
            check.hass_info = fresh
            fresh_rows = aa.catalog(check)
            if (key not in fresh_rows or
                    (key[0] == aa.ENTITY and key[1] not in fresh.entities) or
                    item["fingerprint"] != aa.fingerprint(check, fresh_rows, key)):
                return error("Registry or group changed. Preview again.", 409)
            before = run(state.hass.observed_states(item["ids"]))
            if restoration := item.get("restoration"):
                if any(before.get(entity_id) != expected
                       for entity_id, expected in restoration["expected_states"].items()):
                    return error("Observed state changed after the test.", 409)
            coordinator = ConversationCoordinator(state)
            plan = run(coordinator.handle("alias-test-" + secrets.token_urlsafe(16),
                       item["command"], "it", turn_id=secrets.token_urlsafe(16),
                       expected_action=item["action"], expected_revision=item["revision"]))
            after = {}
            if plan.kind == "accepted":
                deadline = time.monotonic() + OBSERVATION_SECONDS
                while True:
                    try:
                        remaining = max(0.01, deadline - time.monotonic())
                        after = run(asyncio.wait_for(state.hass.observed_states(item["ids"]),
                                                     timeout=remaining))
                    except Exception:
                        break
                    if observed_change(item["ids"], before, after):
                        break
                    if time.monotonic() >= deadline:
                        break
                    time.sleep(min(0.5, max(0, deadline - time.monotonic())))
            item.update(before=before, after=after, outcome=plan.kind)
            return jsonify({"before": before, "after": after, "outcome": plan.kind,
                            "token": results.put(item)})
        except Exception:
            return error("Unconfirmed result. Check the devices before retrying.", 502)

    @app.route("/alias/test/confirm", methods=["POST"])
    def alias_test_confirm():
        data = body()
        answer = data.get("result")
        if answer not in ("correct", "wrong", "inconclusive"):
            return error("Enter the observed result.")
        item = results.take(data.get("token"))
        if not item:
            return error("Verification expired.", 409)
        if not state.reload_lock.acquire(blocking=False):
            return error("Settings are busy.", 409)
        try:
            key, rows = item["key"], snapshot()
            if key not in rows or item["fingerprint"] != aa.fingerprint(state, rows, key):
                return error("Settings changed.", 409)
            target = {"alias": item["alias"], "kind": key[0], "id": key[1]}
            if restoration := item.get("restoration"):
                return jsonify({**target, "status": restoration["status"],
                                "restore": None, "restore_token": None})
            changed = observed_change(item["ids"], item["before"], item["after"])
            status = (aa.FIX if answer == "wrong" or item["outcome"] == "error" else aa.VERIFIED
                      if answer == "correct" and item["outcome"] == "accepted" and changed
                      else aa.PENDING)
            candidate = copy.deepcopy(state.overrides)
            aa.record_verification(state, candidate, rows, key, item["alias"], status)
            persist(candidate)
            # Restoration is offered only for a uniform reversible on/off transition.
            prior = set(item["before"].values())
            current = set(item["after"].values())
            restore = ("spegnere" if prior == {"off"} and current == {"on"} else "accendere"
                       if prior == {"on"} and current == {"off"} else None) if (
                           changed and item["outcome"] == "accepted") else None
            restore_token = None
            if restore:
                restore_token = restorations.put({
                    "key": key, "alias": item["alias"], "fingerprint": item["fingerprint"],
                    "revision": state.configuration_revision, "direction": restore, "status": status,
                    "expected_states": {entity_id: item["after"][entity_id]
                                        for entity_id in item["ids"]},
                })
            return jsonify({**target, "status": status, "restore": restore,
                            "restore_token": restore_token})
        finally:
            state.reload_lock.release()


async def _fetch(state, names):
    info = await state.hass.get_home_info()
    tools = await state.hass.get_script_tools(info, names)
    if not tools:
        raise ValueError("Incomplete catalog.")
    return info, tools

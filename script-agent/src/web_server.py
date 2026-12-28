# Modified for Assist Hybrid. Copyright 2026 Domenico Mattia Latrofa. Apache-2.0.
import asyncio
import copy
from dataclasses import asdict, dataclass
import json
import hashlib
import hmac
import logging
import secrets
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple, Union

from flask import Flask, Response, jsonify, redirect, render_template, request, url_for
from flask.typing import ResponseReturnValue

import benchmark
from action_validation import DirectLight
from alias_admin import apply_candidate as _apply_candidate
import overrides
from providers import (DEFAULT_CHATGPT_CATALOG_MODE, LUNA_MODEL, ProviderConfig, OpenAIProvider,
                       ProviderError, TerminalReply, protect_secrets, redact_content)
from benchmark import Fixture
from const import AppState
from conversation import ConversationCoordinator, SessionStore, script_availability
from gemma4_recognizer import (
    DEFAULT_SYSTEM_PROMPT,
    DEFAULT_USER_PROMPT,
    PROMPT_PLACEHOLDERS,
    normalize_prompt,
    validate_prompts,
)
from hass_api import HomeAssistantInfo, SatelliteInfo, ServiceDispatchError, ServiceReceipt, Tool
from overrides import AREA, ENTITY, FLOOR, NAME_KINDS, NameOverrides, ScriptOverrides
from tool_mapping import MappedCall, map_tool_call, required_fields

from web_security import install_admin_security, read_secret
from pipeline_metrics import pipeline_metrics

_LOGGER = logging.getLogger(__name__)

MAX_PASSES = 10
MIN_MAX_TOKENS = 16
MAX_MAX_TOKENS = 512
PENDING_RUN_TTL = 300.0
MAX_PENDING_RUNS = 100
SCRIPT_CALL_TIMEOUT = 30.0

# Names shown per enum field before collapsing into "+N more".
ENUM_SAMPLE = 5

# Seconds to wait for Home Assistant when re-reading it.
HASS_TIMEOUT = 60.0


@dataclass(frozen=True)
class _PendingRun:
    created: float
    script_id: str
    variables: Dict[str, Any]
    revision: int
    direct_light: Optional[DirectLight]


class _SingleLightChanged(Exception):
    pass


def _call_script(
    state: AppState, script_id: str, variables: Dict[str, Any],
    *, direct_light: Optional[DirectLight] = None,
) -> ServiceReceipt:
    """Call a script from the web thread on the app's event loop."""
    if state.loop is None:
        raise RuntimeError("Home Assistant event loop is unavailable")

    deadline = time.monotonic() + SCRIPT_CALL_TIMEOUT

    async def dispatch():
        if time.monotonic() >= deadline:
            raise TimeoutError
        if direct_light is not None:
            try:
                same_light = await ConversationCoordinator(state)._same_single_light(direct_light)
            except ServiceDispatchError as error:
                raise _SingleLightChanged from error
            if not same_light:
                raise _SingleLightChanged
        availability = script_availability(
            state, MappedCall(script_id.removeprefix("script."), variables), direct_light,
        )
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError
        return await state.hass.call_service(
            "script", "turn_on", service_data={"variables": variables},
            target={"entity_id": script_id}, availability=availability, timeout=remaining,
            can_send=lambda: time.monotonic() < deadline,
        )

    service_call = dispatch()
    try:
        future = asyncio.run_coroutine_threadsafe(service_call, state.loop)
    except RuntimeError:
        service_call.close()
        raise
    try:
        return future.result(timeout=max(0.0, deadline - time.monotonic()))
    except TimeoutError:
        future.cancel()
        raise


def _replacement_global_names(
    current: NameOverrides,
    changes: Dict[str, Any],
    known: Dict[str, Set[str]],
) -> NameOverrides:
    """Build global name replacements without losing per-field exceptions."""
    new_names = NameOverrides(per_script=copy.deepcopy(current.per_script),
                              device=copy.deepcopy(current.device))
    for kind in NAME_KINDS:
        kind_changes = changes.get(kind) or {}
        if not isinstance(kind_changes, dict):
            raise ValueError(f"Names for {kind} must be a mapping")

        for target_id, target_names in kind_changes.items():
            if target_id not in known[kind]:
                # Ignore anything that is not a real target: a name has to
                # resolve to a Home Assistant id to be usable.
                _LOGGER.debug("Ignoring an unknown %s in name overrides", kind)
                continue

            if not isinstance(target_names, list):
                raise ValueError(f"Names for {target_id} must be a list")

            new_names.set_names(
                kind,
                str(target_id),
                [str(name).strip() for name in target_names if str(name).strip()],
            )

    return new_names


def _describe_fields(tool: Tool, names: NameOverrides) -> List[Dict[str, Any]]:
    """Summarize a tool's fields for the web UI."""
    function = tool.tool.get("function") or {}
    params = function.get("parameters") or {}
    props = params.get("properties") or {}
    required = required_fields(tool)

    fields: List[Dict[str, Any]] = []
    for field_name, schema in sorted(props.items()):
        schema = schema or {}
        value_schema = (
            schema.get("items") or {} if schema.get("type") == "array" else schema
        )
        enum = value_schema.get("enum") or []
        name_map = tool.name_map.get(field_name) or {}
        # Names that refer to more than one thing. The satellite's area can often
        # narrow one down at recognition time, but not always, so they are worth
        # showing: giving them distinct names on the Names page always works.
        shared = sorted(name for name, ids in name_map.items() if len(ids) > 1)
        fields.append(
            {
                "name": field_name,
                "type": schema.get("type", "string"),
                "format": value_schema.get("format"),
                "required": field_name in required,
                "enum_count": len(enum),
                "enum_sample": ", ".join(str(value) for value in enum[:ENUM_SAMPLE]),
                "enum_more": max(0, len(enum) - ENUM_SAMPLE),
                # True when the field's names resolve to Home Assistant ids.
                "mapped": bool(name_map),
                "shared_names": shared,
                "shared_sample": ", ".join(shared[:ENUM_SAMPLE]),
                # Set when this field takes names, so the UI can offer the
                # per-field editor and show how many are overridden there.
                "kind": tool.field_kinds.get(field_name),
                "scoped_count": len(names.field_names(tool.name, field_name)),
            }
        )

    return fields


def _describe_script(
    tool: Tool, targeted: bool, names: NameOverrides
) -> Dict[str, Any]:
    function = tool.tool.get("function") or {}
    return {
        "name": tool.name,
        "friendly_name": tool.friendly_name,
        "description": tool.description,
        # What the model is actually told about this script. Falls back to the
        # script's name when it has no description (and no blueprint to borrow
        # one from), which gives the model very little to match on.
        "model_description": function.get("description") or "",
        "has_description": bool(tool.description),
        "exposed": tool.exposed,
        "targeted": targeted,
        # Targeted despite not being exposed to voice in Home Assistant: worth
        # calling out, since this app runs scripts.
        "force_enabled": targeted and not tool.exposed,
        "fields": _describe_fields(tool, names),
    }


def make_web_server(state: AppState, benchmark_fixture_path: Union[str, Path],
                    *, admin_token: Optional[str] = None) -> Flask:
    flask_app = Flask(__name__)
    import home_web
    home_web.install(flask_app, state)
    import alias_web
    alias_web.install(flask_app, state, _apply_candidate)
    if admin_token is None:
        admin_token = read_secret("SCRIPT_AGENT_ADMIN_TOKEN")
    protect_secrets([admin_token])
    install_admin_security(flask_app, admin_token)
    plan = getattr(state, "chatgpt_plan", None)
    if plan is not None:
        from chatgpt_web import install
        install(flask_app, plan)
    provider_credentials = getattr(state, "provider_credentials", None)

    fixture: Optional[Fixture] = None
    fixture_error: Optional[str] = None
    try:
        fixture = benchmark.load_fixture(benchmark_fixture_path)
    except (OSError, ValueError):
        fixture_error = "Could not load benchmark fixture"
        _LOGGER.warning(fixture_error)

    pending_runs: Dict[str, _PendingRun] = {}
    pending_runs_lock = threading.Lock()
    # Dry-run sessions never share state or execution privileges with voice.
    test_coordinator = ConversationCoordinator(state, SessionStore(
        ttl=state.session_ttl, max_turns=state.session_turns))
    test_conversation_lock = threading.Lock()

    def issue_run_token(
        script_id: str, variables: Dict[str, Any], revision: int, direct_light: Optional[DirectLight],
    ) -> str:
        """Keep a resolved call server-side and return its opaque handle."""
        now = time.monotonic()
        token = secrets.token_urlsafe(24)
        with pending_runs_lock:
            expired = [
                run_id
                for run_id, pending in pending_runs.items()
                if (now - pending.created) > PENDING_RUN_TTL
            ]
            for run_id in expired:
                del pending_runs[run_id]
            if len(pending_runs) >= MAX_PENDING_RUNS:
                oldest = min(pending_runs, key=lambda run_id: pending_runs[run_id].created)
                del pending_runs[oldest]
            pending_runs[token] = _PendingRun(now, script_id, copy.deepcopy(variables),
                                              revision, direct_light)
        return token

    @flask_app.context_processor
    def inject_url_for() -> Dict[str, Any]:
        return dict(url_for=url_for)  # pylint: disable=use-dict-literal

    @flask_app.route("/", methods=["GET"])
    def index() -> ResponseReturnValue:
        """Show every script, split by whether the model can call it."""
        if getattr(state, "home_profile", {}).get("automatic"):
            return redirect(url_for("house"))
        scripts = [
            _describe_script(
                tool, state.overrides.scripts.targets(tool), state.overrides.names
            )
            for tool in state.all_tools
        ]
        areas = sorted(
            ({"id": a.area_id, "name": a.name} for a in state.hass_info.areas.values()),
            key=lambda a: a["name"],
        )
        return render_template(
            "home.html",
            targeted=[s for s in scripts if s["targeted"]],
            untargeted=[s for s in scripts if not s["targeted"]],
            can_save=state.overrides_path is not None,
            areas=areas,
        )

    @flask_app.route("/test", methods=["GET"])
    def test_page() -> ResponseReturnValue:
        """Show the interactive sentence tester."""
        satellites = sorted(
            (
                {"id": entity_id, "name": name}
                for entity_id, name in state.hass_info.satellites.items()
            ),
            key=lambda satellite: (
                str(satellite["name"]).casefold(),
                str(satellite["id"]),
            ),
        )
        return render_template("test.html", satellites=satellites)

    # A process-local key makes revision tokens opaque even for low-entropy secrets.
    revision_key = secrets.token_bytes(32)

    def provider_revision(config):
        return hmac.new(revision_key, repr(config.public()).encode() +
                        json.dumps(asdict(config), sort_keys=True).encode(),
                        hashlib.sha256).hexdigest()

    def provider_response(config):
        def label(profile):
            if not profile or profile.kind == "none":
                return "Off"
            if profile.missing_key:
                return "Unavailable (missing key)"
            if profile.kind == "wyoming":
                return "Local Wyoming"
            return "DeepSeek API" if profile.protocol == "deepseek" else "OpenAI-compatible API"

        effective = config.with_file_credentials(provider_credentials)
        live = getattr(getattr(state, "stt_runtime", None), "config", None)
        missing = [role for role in ("primary", "fallback")
                   if (profile := getattr(effective.stt, role)) and profile.missing_key]
        return {"config": redact_content(effective.public()),
                "revision": provider_revision(config),
                "keys_managed": provider_credentials is not None,
                "missing_speech_keys": missing,
                "active_speech": ({"primary": label(live.primary), "fallback": label(live.fallback)}
                                  if live else None),
                "speech_restart_required": bool(live and live != effective.stt.available())}

    def json_body():
        if not request.is_json or (request.content_length or 0) > 40000:
            raise ValueError("JSON request required")
        body = request.get_json(silent=True)
        if not isinstance(body, dict):
            raise ValueError("Invalid request")
        return body

    @flask_app.route("/settings/providers", methods=["GET", "POST"])
    def provider_settings():
        path = getattr(state, "provider_path", None)
        if path is None:
            return jsonify({"error": "Provider settings unavailable"}), 503
        try:
            if request.method == "GET":
                config = ProviderConfig.load(path)
                protect_secrets(config.credentials())
                return jsonify(provider_response(config))
            body = json_body()
            with state.configuration_lock:
                current = ProviderConfig.load(path)
                if not hmac.compare_digest(str(body.get("revision", "")), provider_revision(current)):
                    return jsonify({"error": "Settings changed. Reload first."}), 409
                raw = body.get("config")
                if not isinstance(raw, dict):
                    raise ValueError("Invalid configuration")
                if provider_credentials is not None:
                    profiles = [raw.get(role) for role in ("tools", "chat", "chat_fallback")]
                    speech = raw.get("stt", {})
                    if isinstance(speech, dict):
                        profiles.extend(speech.get(role) for role in ("primary", "fallback"))
                    if any(isinstance(profile, dict) and (profile.get("api_key") or profile.get("clear_key"))
                           for profile in profiles):
                        return jsonify(error="Provider keys are managed in the deployment secret file"), 400
                for role in ("tools", "chat", "chat_fallback"):
                    profile = raw.get(role)
                    if isinstance(profile, dict):
                        old = getattr(current, role)
                        if not isinstance(profile.get("endpoint", ""), str):
                            raise ValueError("Invalid endpoint")
                        if profile.get("clear_key"):
                            profile["api_key"] = ""
                        elif not profile.get("api_key") and old:
                            # Never forward a saved credential to a new endpoint.
                            if profile.get("endpoint", "").rstrip("/") != old.endpoint:
                                profile["api_key"] = ""
                            else:
                                profile["api_key"] = old.api_key
                speech = raw.get("stt", {})
                if not isinstance(speech, dict):
                    raise ValueError("Invalid STT configuration")
                for role in ("primary", "fallback"):
                    profile = speech.get(role)
                    old = getattr(current.stt, role)
                    if profile is not None and not isinstance(profile, dict):
                        raise ValueError("Invalid STT profile")
                    if isinstance(profile, dict):
                        if not isinstance(profile.get("endpoint", ""), str):
                            raise ValueError("Invalid STT endpoint")
                        key = profile.get("api_key", "")
                        if profile.get("clear_key"):
                            profile["api_key"] = ""
                        elif not isinstance(key, str) or key != key.strip():
                            raise ValueError("Invalid STT key")
                        elif not key and old:
                            profile["api_key"] = (old.api_key if profile.get("endpoint", "").rstrip("/")
                                                  == old.endpoint else "")
                if "stt" not in raw:
                    # Older clients edit only LLM profiles. Validate only newly supplied keys.
                    raw["stt"] = asdict(current.stt)
                raw.setdefault("extended_history", current.extended_history)
                tools = raw.get("tools")
                if isinstance(tools, dict) and tools.get("kind") == "chatgpt":
                    catalog_mode = (current.catalog_mode if current.tools.kind == "chatgpt"
                                    else DEFAULT_CHATGPT_CATALOG_MODE)
                    raw.setdefault("catalog_mode", catalog_mode)
                chat = raw.get("chat") or {}
                if isinstance(chat, dict):
                    raw.setdefault("deepseek_home_context", current.deepseek_home_context
                                   and chat.get("kind") == current.chat.kind
                                   and chat.get("endpoint", "").rstrip("/") == current.chat.endpoint)
                candidate = ProviderConfig.parse(raw)
                protect_secrets(candidate.credentials())
                if provider_credentials is not None:
                    candidate = candidate.with_file_credentials({})
                candidate.save(path)
                state.configuration_revision += 1
            saved = provider_response(candidate)
            missing = saved["missing_speech_keys"]
            message = ("Saved. Configure the missing speech key before restarting." if missing else
                       "Saved. Restart to activate provider changes.")
            return jsonify({**saved, "message": message})
        except (ValueError, OSError, TypeError):
            return jsonify({"error": "Invalid settings or unable to save"}), 400

    @flask_app.route("/settings/providers/test", methods=["POST"])
    def provider_test():
        path = getattr(state, "provider_path", None)
        if path is None:
            return jsonify({"error": "Provider settings unavailable"}), 503
        try:
            body = json_body()
            role = body.get("role")
            stored_config = ProviderConfig.load(path)
            protect_secrets(stored_config.credentials())
            config = stored_config.with_file_credentials(provider_credentials)
            if role in ("stt_primary", "stt_fallback"):
                from stt import transcribe, AudioFormat, SttError
                profile = getattr(config.stt, role.removeprefix("stt_"))
                if not profile:
                    raise ValueError()
                if profile.missing_key:
                    return jsonify(error="Configure the speech API key before testing."), 400
                # Explicit test sends one second of synthetic silence only.
                try:
                    asyncio.run(transcribe(profile, bytes(32000), AudioFormat(), "it", probe=True))
                except SttError:
                    return jsonify({"error": "STT failed or returned no speech"}), 400
                return jsonify({"message": "STT endpoint accepted synthetic audio."})
            if role not in ("tools", "chat", "chat_fallback"):
                raise ValueError()
            profile = getattr(config, role)
            if not profile or profile.kind not in ("api", "local", "chatgpt"):
                raise ValueError()
            # This explicit test may incur provider charges. It sends no HA data.
            backend = plan.provider(profile) if plan is not None else OpenAIProvider(profile)
            if role == "tools":
                probe = "connection_probe"
                backend.reload([{
                    "type": "function",
                    "function": {
                        "name": probe,
                        "description": "Check that the provider can return a tool call.",
                        "parameters": {"type": "object", "properties": {}, "additionalProperties": False},
                    },
                }])
                calls, _ = backend.get_tool_calls_with_history(f"Call {probe} once with no arguments.", "en", [])
                if calls != [(probe, {})]:
                    return jsonify({"error": "Provider did not return the expected test tool call."}), 400
            elif isinstance(backend.chat("Reply OK.", []), TerminalReply):
                return jsonify(error="The provider declined or cancelled the test."), 400
            return jsonify({"message": "Connection succeeded."})
        except (ValueError, OSError, ProviderError):
            return jsonify({"error": "Connection failed or provider not configured"}), 400

    @flask_app.route("/settings/instructions", methods=["GET", "POST"])
    def instruction_settings():
        instructions = getattr(state, "instructions", None)
        if instructions is None:
            return jsonify({"error": "Instructions unavailable"}), 503
        try:
            if request.method == "GET":
                name = request.args.get("name", "AGENT")
                return jsonify({"names": instructions.names(), "content": instructions.read(name)})
            body = json_body()
            with state.configuration_lock:
                name = body.get("name")
                # Reject stale edits using the exact previously read content.
                old = instructions.read(name)
                if body.get("previous") != old:
                    return jsonify({"error": "Instructions changed. Reload first."}), 409
                instructions.write(name, body.get("content"))
                state.configuration_revision += 1
            return jsonify({"message": "Saved."})
        except (ValueError, OSError, TypeError, UnicodeError):
            return jsonify({"error": "Instruction file unreadable or invalid. Check its encoding, size and permissions before retrying."}), 400

    @flask_app.route("/settings", methods=["GET"])
    def settings_page() -> ResponseReturnValue:
        """Show runtime model information and editable recognition settings."""
        model = state.recognizer.describe()
        return render_template(
            "settings.html",
            model=model,
            speech_languages=sorted(getattr(getattr(state, "stt_runtime", None), "languages", ())),
            provider_enabled=hasattr(state, "provider_path"),
            chatgpt_enabled=plan is not None,
            default_chatgpt_model=LUNA_MODEL,
            default_chatgpt_catalog_mode=DEFAULT_CHATGPT_CATALOG_MODE,
            remote_model=isinstance(state.recognizer, __import__("providers").ToolAdapter),
            context_mode="fixed" if state.recognizer.n_ctx is not None else "automatic",
            max_tokens_source=(
                "web setting"
                if state.overrides.max_tokens is not None
                else "app startup option"
            ),
            can_save=state.overrides_path is not None,
            min_max_tokens=MIN_MAX_TOKENS,
            max_max_tokens=MAX_MAX_TOKENS,
            system_prompt=normalize_prompt(state.recognizer.system_prompt),
            user_prompt=normalize_prompt(state.recognizer.user_prompt),
            default_system_prompt=normalize_prompt(DEFAULT_SYSTEM_PROMPT),
            default_user_prompt=normalize_prompt(DEFAULT_USER_PROMPT),
            prompts_customized=(state.overrides.system_prompt is not None)
            or (state.overrides.user_prompt is not None),
            placeholders=sorted(PROMPT_PLACEHOLDERS.items()),
        )

    @flask_app.route("/settings/prompts", methods=["POST"])
    def settings_prompts_apply() -> ResponseReturnValue:
        if isinstance(state.recognizer, __import__("providers").ToolAdapter):
            return jsonify({"error": "Use provider settings for this model"}), 400
        """Apply and persist the system and user prompts."""
        if state.overrides_path is None:
            return jsonify({"error": "No settings file is configured"}), 503
        if not state.recognizer.ready:
            return jsonify({"error": "Model is still loading"}), 503

        body = request.get_json(silent=True) or {}
        system_prompt = body.get("system_prompt")
        user_prompt = body.get("user_prompt")
        if not isinstance(system_prompt, str) or not isinstance(user_prompt, str):
            return jsonify({"error": "Both prompts are required"}), 400

        try:
            system_prompt, user_prompt = validate_prompts(system_prompt, user_prompt)
        except ValueError as err:
            return jsonify({"error": str(err)}), 400

        if not state.reload_lock.acquire(blocking=False):
            return jsonify({"error": "Already applying a change"}), 409

        old_system_prompt = state.recognizer.system_prompt
        old_user_prompt = state.recognizer.user_prompt
        candidate_overrides = copy.deepcopy(state.overrides)
        # A prompt that matches the default is not recorded, so the app keeps
        # following the default if a later version improves it.
        candidate_overrides.system_prompt = (
            None
            if system_prompt == normalize_prompt(DEFAULT_SYSTEM_PROMPT)
            else system_prompt
        )
        candidate_overrides.user_prompt = (
            None
            if user_prompt == normalize_prompt(DEFAULT_USER_PROMPT)
            else user_prompt
        )

        state.begin_model_change()
        try:
            future = state.llama_executor.submit(
                state.recognizer.set_prompts, system_prompt, user_prompt
            )
            future.result()
            try:
                overrides.save(state.overrides_path, candidate_overrides)
            except Exception:
                # Keep the persisted and effective prompts aligned if writing fails.
                rollback = state.llama_executor.submit(
                    state.recognizer.set_prompts, old_system_prompt, old_user_prompt
                )
                rollback.result()
                raise
            state.overrides = candidate_overrides
        except ValueError as err:
            return jsonify({"error": str(err)}), 400
        except Exception:  # pylint: disable=broad-except
            _LOGGER.error("Failed to apply prompts")
            return jsonify({"error": "Could not apply prompts"}), 500
        finally:
            state.end_model_change()
            state.reload_lock.release()

        return jsonify(
            {
                "system_prompt": state.recognizer.system_prompt,
                "user_prompt": state.recognizer.user_prompt,
                "customized": (candidate_overrides.system_prompt is not None)
                or (candidate_overrides.user_prompt is not None),
                "n_ctx": (
                    state.recognizer.llm.n_ctx()
                    if state.recognizer.llm is not None
                    else None
                ),
            }
        )

    @flask_app.route("/settings", methods=["POST"])
    def settings_apply() -> ResponseReturnValue:
        if isinstance(state.recognizer, __import__("providers").ToolAdapter):
            return jsonify({"error": "Use provider settings for this model"}), 400
        """Apply and persist the maximum generation length."""
        if state.overrides_path is None:
            return jsonify({"error": "No settings file is configured"}), 503
        if not state.recognizer.ready:
            return jsonify({"error": "Model is still loading"}), 503

        body = request.get_json(silent=True) or {}
        max_tokens = body.get("max_tokens")
        if (
            not isinstance(max_tokens, int)
            or isinstance(max_tokens, bool)
            or not (MIN_MAX_TOKENS <= max_tokens <= MAX_MAX_TOKENS)
        ):
            return (
                jsonify(
                    {
                        "error": (
                            f"Maximum tokens must be an integer from "
                            f"{MIN_MAX_TOKENS} to {MAX_MAX_TOKENS}"
                        )
                    }
                ),
                400,
            )

        if not state.reload_lock.acquire(blocking=False):
            return jsonify({"error": "Already applying a change"}), 409

        old_max_tokens = state.recognizer.max_tokens
        candidate_overrides = copy.deepcopy(state.overrides)
        candidate_overrides.max_tokens = max_tokens
        state.begin_model_change()
        try:
            future = state.llama_executor.submit(
                state.recognizer.set_max_tokens, max_tokens
            )
            future.result()
            try:
                overrides.save(state.overrides_path, candidate_overrides)
            except Exception:
                # Keep the persisted and effective values aligned if writing fails.
                rollback = state.llama_executor.submit(
                    state.recognizer.set_max_tokens, old_max_tokens
                )
                rollback.result()
                raise
            state.overrides = candidate_overrides
        except Exception:  # pylint: disable=broad-except
            _LOGGER.error("Failed to apply maximum tokens")
            return jsonify({"error": "Could not apply setting"}), 500
        finally:
            state.end_model_change()
            state.reload_lock.release()

        return jsonify(state.recognizer.describe())

    def _fetch_from_hass(
        candidate_overrides: overrides.Overrides,
    ) -> tuple[HomeAssistantInfo, List[Tool]]:
        """Re-read Home Assistant and build tools without changing live state.

        Runs the fetch on the app's event loop, since the web server is a
        separate thread. Candidate name overrides are applied while the tools
        are built, but nothing is committed until the model accepts the prefix.
        """
        assert state.loop is not None, "No event loop"

        async def fetch() -> Tuple[HomeAssistantInfo, List[Tool]]:
            hass_info = await state.hass.get_home_info()
            all_tools = await state.hass.get_script_tools(
                hass_info, candidate_overrides.names
            )
            return hass_info, all_tools

        hass_info, all_tools = asyncio.run_coroutine_threadsafe(
            fetch(), state.loop
        ).result(timeout=HASS_TIMEOUT)

        if not all_tools:
            # Nothing came back, so this is not a trustworthy snapshot: keep
            # what we have rather than pruning against it.
            raise RuntimeError("Home Assistant returned no scripts")

        return hass_info, all_tools

    @flask_app.route("/reload", methods=["POST"])
    def reload_from_hass() -> ResponseReturnValue:
        """Re-read Home Assistant, then rebuild the tools and model prefix.

        The app otherwise reads Home Assistant once, at start, so this is how a
        newly exposed script or a renamed entity is picked up.
        """
        if not state.recognizer.ready:
            return jsonify({"error": "Model is still loading"}), 503

        if not state.reload_lock.acquire(blocking=False):
            return jsonify({"error": "Already applying a change"}), 409

        try:
            candidate_overrides = copy.deepcopy(state.overrides)
            hass_info, all_tools = _fetch_from_hass(candidate_overrides)
            targeted = _apply_candidate(
                state, hass_info, all_tools, candidate_overrides
            )
        except Exception:  # pylint: disable=broad-except
            _LOGGER.error("Failed to reload from Home Assistant")
            return jsonify({"error": "Could not reload"}), 500
        finally:
            state.reload_lock.release()

        return jsonify(
            {
                "num_scripts": len(state.all_tools),
                "num_targeted": len(targeted),
            }
        )

    def _requested_names(body: Dict[str, Any]) -> Optional[Set[str]]:
        """The script names the page wants targeted, or None if malformed."""
        names = body.get("targeted")
        if not isinstance(names, list):
            return None

        known = {tool.name for tool in state.all_tools}
        return {str(name) for name in names} & known

    @flask_app.route("/overrides/estimate", methods=["POST"])
    def overrides_estimate() -> ResponseReturnValue:
        """Report what a prospective tool set would cost, before applying it."""
        body = request.get_json(silent=True) or {}
        names = _requested_names(body)
        if names is None:
            return jsonify({"error": "No script list given"}), 400

        tools = [tool.tool for tool in state.all_tools if tool.name in names]
        return jsonify(
            {
                "num_tools": len(tools),
                "n_ctx": state.recognizer.required_n_ctx(tools),
                "current_n_ctx": (
                    state.recognizer.llm.n_ctx()
                    if state.recognizer.llm is not None
                    else None
                ),
                "fixed_n_ctx": state.recognizer.n_ctx is not None,
            }
        )

    @flask_app.route("/overrides", methods=["POST"])
    def overrides_apply() -> ResponseReturnValue:
        """Change which scripts are targeted, then rebuild the model prefix.

        Recognition is unavailable while the prefix is rebuilt, which can take
        minutes on slow hardware, so this is deliberately an explicit action
        rather than something that happens per checkbox.
        """
        if not state.recognizer.ready:
            return jsonify({"error": "Model is still loading"}), 503

        body = request.get_json(silent=True) or {}
        names = _requested_names(body)
        if names is None:
            return jsonify({"error": "No script list given"}), 400

        # A second apply while one is in flight would race on the model.
        if not state.reload_lock.acquire(blocking=False):
            return jsonify({"error": "Already applying a change"}), 409

        try:
            new_script_overrides = ScriptOverrides(
                actions=copy.deepcopy(state.overrides.scripts.actions),
                domains=copy.deepcopy(state.overrides.scripts.domains),
                enabled={
                    tool.name
                    for tool in state.all_tools
                    if (tool.name in names) and not tool.exposed
                },
                disabled={
                    tool.name
                    for tool in state.all_tools
                    if (tool.name not in names) and tool.exposed
                },
            )
            try:
                candidate_overrides = copy.deepcopy(state.overrides)
                candidate_overrides.scripts = new_script_overrides
                targeted = _apply_candidate(
                    state,
                    state.hass_info,
                    state.all_tools,
                    candidate_overrides,
                )
            except Exception:  # pylint: disable=broad-except
                _LOGGER.error("Failed to apply script overrides")
                return jsonify({"error": "Could not apply changes"}), 500

            return jsonify(
                {
                    "num_targeted": len(targeted),
                    "enabled": sorted(new_script_overrides.enabled),
                    "disabled": sorted(new_script_overrides.disabled),
                    "n_ctx": (
                        state.recognizer.llm.n_ctx()
                        if state.recognizer.llm is not None
                        else None
                    ),
                }
            )
        finally:
            state.reload_lock.release()

    @flask_app.route("/tools.json", methods=["GET"])
    def tools_json() -> ResponseReturnValue:
        """The tools as given to the model (OpenAI function spec), for debugging."""
        tools = [tool.tool for tool in state.tools.values()]
        return Response(json.dumps(tools, indent=2), mimetype="application/json")

    def resolve_test_satellite(body):
        satellite_id = str(body.get("satellite_id") or "").strip() or None
        if not satellite_id:
            return None, None
        if satellite_id not in state.hass_info.satellites:
            return None, (jsonify({"error": "Unknown satellite"}), 400)
        if state.loop is None:
            return None, (jsonify({"error": "Home Assistant event loop is unavailable"}), 503)
        try:
            future = asyncio.run_coroutine_threadsafe(
                state.hass.get_satellite_info(satellite_id=satellite_id), state.loop)
            return future.result(timeout=HASS_TIMEOUT), None
        except Exception:
            _LOGGER.warning("Could not resolve test satellite")
            return None, (jsonify({"error": "Could not resolve satellite"}), 502)

    @flask_app.route("/test", methods=["POST"])
    def test() -> ResponseReturnValue:
        """Recognize one sentence and report what it would run, without running it."""
        body = request.get_json(silent=True) or {}
        text = str(body.get("text") or "").strip()
        if not text:
            return jsonify({"error": "No text given"}), 400
        language = str(body.get("language") or "").strip() or "en"

        if not state.recognizer.ready:
            return jsonify({"error": "Model is still loading"}), 503

        satellite, error = resolve_test_satellite(body)
        if error:
            return error

        start_time = time.monotonic()
        revision = state.configuration_revision
        with test_conversation_lock:
            plan = asyncio.run(test_coordinator.plan(
                "single-" + secrets.token_urlsafe(16), text, language, satellite))
        latency_ms = (time.monotonic() - start_time) * 1000.0
        if revision != state.configuration_revision or state.model_rebuilding.is_set():
            return jsonify({"error": "Configuration changed; test the command again"}), 409
        calls = []
        for call in plan.calls:
            variables = dict(call.variables)
            if plan.kind == "action" and satellite:
                variables["satellite"] = satellite.as_script_variable(language)
            can_run = (plan.kind == "action" and not getattr(plan, "_following_read", None)
                       and len(plan.calls) == 1
                       and plan.source not in ("batch-run", "home-extra"))
            call_info = {
                "script_id": call.script_id, "unknown_tool": False,
                "can_run": can_run, "variables": variables,
                "unresolved": call.unresolved, "ambiguous": call.ambiguous,
                "missing_required": call.missing_required,
            }
            if can_run:
                call_info["run_id"] = issue_run_token(call.script_id, variables, revision, plan._direct_light)
            calls.append(call_info)
        return jsonify({"text": plan.text, "latency_ms": latency_ms, "calls": calls,
                        "kind": plan.kind, "issues": plan.issues, "targets": plan.targets})

    @flask_app.route("/test/stt/diagnostics", methods=["GET"])
    def stt_diagnostics():
        runtime = getattr(state, "stt_runtime", None)
        diagnostics = getattr(state, "diagnostics", None)
        if diagnostics is not None:
            events = [event["stages"][0] for event in diagnostics.snapshot()
                      if event["source"] == "stt"]
        else:
            events = list(runtime.diagnostics.copy()) if runtime else []
        return jsonify({"events": events})

    @flask_app.route("/test/stt", methods=["POST"])
    def test_stt():
        """Explicit audio simulation. It never dispatches an HA service call."""
        from stt import AudioFormat, MAX_AUDIO, SttRuntime, SttError
        import copy
        import io
        import wave
        runtime = getattr(state, "stt_runtime", None)
        if not runtime or runtime.config.primary.kind == "none":
            return jsonify({"error": "STT is not configured"}), 400
        if (request.content_length or 0) > 2 * MAX_AUDIO + 65536:
            return jsonify({"error": "Audio too large"}), 400
        if any(p and p.kind == "api" for p in (runtime.config.primary, runtime.config.fallback)):
            if request.form.get("allow_remote") != "yes":
                return jsonify({"error": "Explicit API audio consent required"}), 400
        try:
            language = request.form.get("language", "it")
            if language not in ("en", "it"):
                raise ValueError()
            samples = []
            for name in ("first", "second"):
                upload = request.files.get(name)
                if not upload:
                    samples.append(None)
                    continue
                raw = upload.read(MAX_AUDIO + 45)
                with wave.open(io.BytesIO(raw), "rb") as wav:
                    fmt = AudioFormat(wav.getframerate(), wav.getsampwidth(), wav.getnchannels())
                    if not fmt.valid() or wav.getcomptype() != "NONE" or wav.getnframes()*2 > MAX_AUDIO:
                        raise ValueError()
                    audio = wav.readframes(wav.getnframes())
                    if not audio or len(audio) != wav.getnframes()*2:
                        raise ValueError()
                    samples.append(audio)
            if samples[0] is None:
                raise ValueError()
            typed = request.form.get("answer", "").strip()[:4000]
            async def simulate():
                isolated = copy.copy(state)
                speech = SttRuntime(runtime.config, accelerator=getattr(runtime, "accelerator", None))
                isolated.stt_runtime = speech
                coord = ConversationCoordinator(isolated)
                session = secrets.token_urlsafe(24)
                results = []
                for i, audio in enumerate(samples):
                    if i and results[-1]["kind"] != "clarify":
                        break
                    if audio is None and (not i or not typed):
                        break
                    turn, token = secrets.token_urlsafe(24), secrets.token_urlsafe(32)
                    text = (await speech.primary(turn, token, audio, AudioFormat(), language, session,
                                                 revision=isolated.configuration_revision)
                            if audio is not None else typed)
                    if audio is not None and not text:
                        results.append({"transcript": "", "kind": "no-speech", "response": "",
                                        "issues": ["no-speech"], "stt": {}})
                        break
                    plan = await coord.handle(session, text, language, turn_id=turn,
                                              dry_run=True, audio_token=token if audio is not None else None)
                    results.append({"transcript": text, "kind": plan.kind, "response": plan.text,
                                    "issues": plan.issues, "stt": plan.stt})
                speech.vault.discard(session, *list(speech.vault.records))
                return {"turns": results, "diagnostics": list(speech.diagnostics)}
            return jsonify(asyncio.run(simulate()))
        except (ValueError, EOFError, wave.Error, SttError, OSError):
            return jsonify({"error": "Audio or STT unavailable"}), 400

    @flask_app.route("/test/conversation", methods=["POST"])
    def test_conversation() -> ResponseReturnValue:
        """Run a multi-turn simulation. No execution token is ever issued."""
        body = request.get_json(silent=True) or {}
        text = body.get("text")
        if not isinstance(text, str) or not text.strip() or len(text) > 4000:
            return jsonify({"error": "A command of at most 4000 characters is required"}), 400
        if not state.recognizer.ready or state.model_rebuilding.is_set():
            return jsonify({"error": "Model is still loading"}), 503
        session_id = body.get("session_id")
        if not isinstance(session_id, str) or not session_id or len(session_id) > 128:
            return jsonify({"error": "A session ID is required"}), 400
        language = str(body.get("language") or "en")[:16]
        satellite, error = resolve_test_satellite(body)
        if error:
            return error
        with test_conversation_lock:
            plan = asyncio.run(test_coordinator.handle(
                session_id, text, language, satellite=satellite, dry_run=True))
        return jsonify(asdict(plan))

    @flask_app.route("/test/run", methods=["POST"])
    def test_run() -> ResponseReturnValue:
        """Run one resolved test result exactly once."""
        body = request.get_json(silent=True) or {}
        run_id = body.get("run_id")
        if not isinstance(run_id, str) or not run_id:
            return jsonify({"error": "No test run given"}), 400
        if state.model_rebuilding.is_set():
            return jsonify({"error": "Model configuration is changing"}), 409

        now = time.monotonic()
        with pending_runs_lock:
            pending = pending_runs.pop(run_id, None)
        if pending is None or (now - pending.created) > PENDING_RUN_TTL:
            return jsonify({"error": "This test result expired; test it again"}), 404

        script_id = pending.script_id
        tool_id = script_id.removeprefix("script.")
        if tool_id not in state.tools:
            return jsonify({"error": "This script is no longer targeted"}), 409

        if not state.configuration_lock.acquire(blocking=False):
            return jsonify({"error": "Model configuration is changing"}), 409
        try:
            if state.model_rebuilding.is_set() or pending.revision != state.configuration_revision:
                return jsonify({"error": "Configuration changed; test the command again"}), 409
            receipt = _call_script(state, script_id, pending.variables, direct_light=pending.direct_light)
        except _SingleLightChanged:
            return jsonify({"error": "Could not verify that the light is still the only one in its area"}), 409
        except ServiceDispatchError as error:
            if error.issue == "script-unavailable":
                return jsonify({"error": "The script is unavailable in Home Assistant"}), 409
            if error.issue == "target-unavailable":
                return jsonify({"error": "A required target is unavailable in Home Assistant"}), 409
            if error.issue == "service-not-sent":
                return jsonify({"error": "The command could not be sent to Home Assistant"}), 502
            if error.issue == "service-rejected":
                return jsonify({"error": "Home Assistant rejected the command"}), 502
            _LOGGER.warning("Could not confirm the tested script execution")
            return jsonify({"error": "Could not confirm the script execution"}), 502
        except Exception:  # pylint: disable=broad-except
            _LOGGER.warning("Could not confirm the tested script execution")
            return jsonify({"error": "Could not confirm the script execution"}), 502
        finally:
            state.configuration_lock.release()

        result = {"script_id": script_id}
        if isinstance(receipt, ServiceReceipt) and receipt.partial_availability:
            result["partial_availability"] = True
        return jsonify(result)

    def _name_rows() -> Dict[str, List[Dict[str, Any]]]:
        """Every nameable target, with the names the model is currently offered.

        Only entities exposed to Assist reach the enums, so those are the only
        ones worth listing; all areas and floors are always available.
        """
        info = state.hass_info
        names = state.overrides.names
        rows: Dict[str, List[Dict[str, Any]]] = {}

        def row(
            kind: str, target_id: str, default_names: List[str], extra: str = ""
        ) -> Dict[str, Any]:
            current = names.names_for(kind, target_id, default_names)
            return {
                "id": target_id,
                "default_names": default_names,
                "names": current,
                "overridden": names.is_overridden(kind, target_id),
                "excluded": not current,
                "extra": extra,
            }

        rows[ENTITY] = [
            row(ENTITY, entity.entity_id, [n for n in entity.names if n], entity.domain)
            for entity in sorted({**info.catalog_entities, **info.entities}.values(), key=lambda e: e.entity_id)
        ]
        rows[AREA] = [
            row(AREA, area.area_id, [n for n in area.names if n])
            for area in sorted(info.areas.values(), key=lambda a: a.area_id)
        ]
        rows[FLOOR] = [
            row(FLOOR, floor.floor_id, [n for n in floor.names if n])
            for floor in sorted(info.floors.values(), key=lambda f: f.floor_id)
        ]
        return rows

    @flask_app.route("/names", methods=["GET"])
    def names_page() -> ResponseReturnValue:
        """Edit what the model may call each entity, area, and floor."""
        return render_template(
            "names.html",
            rows=_name_rows(),
            can_save=state.overrides_path is not None,
        )

    def _default_names(kind: str, target_id: str) -> List[str]:
        """Home Assistant's own names for one target."""
        info = state.hass_info
        if kind == ENTITY:
            target: Any = info.entities.get(target_id)
        elif kind == AREA:
            target = info.areas.get(target_id)
        else:
            target = info.floors.get(target_id)

        return [name for name in target.names if name] if target else []

    @flask_app.route("/names/field", methods=["GET"])
    def names_field_page() -> ResponseReturnValue:
        """Edit names for one script's field only.

        Reached from that field on the Scripts page, so the list is already the
        one that misbehaved: the field's own candidates, after its domain filter.
        """
        script_name = str(request.args.get("script") or "")
        field_key = str(request.args.get("field") or "")
        tool = next((t for t in state.all_tools if t.name == script_name), None)
        if (tool is None) or (field_key not in tool.field_kinds):
            if request.args.get("format") == "json":
                return jsonify({"error": "Unknown script field"}), 404
            return (
                render_template(
                    "names_field.html", tool=None, script=script_name, field=field_key
                ),
                404,
            )

        kind = tool.field_kinds[field_key]
        scoped = state.overrides.names.field_names(script_name, field_key)
        rows: List[Dict[str, Any]] = []
        for target_id in tool.field_targets.get(field_key, []):
            default_names = _default_names(kind, target_id)
            # What this target is called everywhere else, which is what an empty
            # per-field override falls back to.
            global_names = state.overrides.names.names_for(
                kind, target_id, default_names
            )
            current = scoped.get(target_id, global_names)
            rows.append(
                {
                    "id": target_id,
                    "global_names": global_names,
                    "names": current,
                    "overridden": target_id in scoped,
                    "excluded": not current,
                }
            )

        rows = sorted(rows, key=lambda r: str(r["id"]))
        can_save = state.overrides_path is not None
        if request.args.get("format") == "json":
            return jsonify(
                {
                    "script": script_name,
                    "friendly_name": tool.friendly_name,
                    "field": field_key,
                    "kind": kind,
                    "rows": rows,
                    "can_save": can_save,
                }
            )

        return render_template(
            "names_field.html",
            tool=tool,
            script=script_name,
            field=field_key,
            kind=kind,
            rows=rows,
            can_save=can_save,
        )

    @flask_app.route("/names/field", methods=["POST"])
    def names_field_apply() -> ResponseReturnValue:
        """Replace one script field's name overrides, then rebuild."""
        if not state.recognizer.ready:
            return jsonify({"error": "Model is still loading"}), 503

        body = request.get_json(silent=True) or {}
        script_name = str(body.get("script") or "")
        field_key = str(body.get("field") or "")
        changes = body.get("names")
        if not isinstance(changes, dict):
            return jsonify({"error": "No names given"}), 400

        tool = next((t for t in state.all_tools if t.name == script_name), None)
        if (tool is None) or (field_key not in tool.field_kinds):
            return jsonify({"error": "Unknown script field"}), 404

        # Only ids this field could actually refer to; anything else could never
        # be resolved and would just rot in the file.
        candidates = set(tool.field_targets.get(field_key, []))
        scoped = {
            str(target_id): [
                str(name).strip() for name in target_names if str(name).strip()
            ]
            for target_id, target_names in changes.items()
            if (target_id in candidates) and isinstance(target_names, list)
        }

        if not state.reload_lock.acquire(blocking=False):
            return jsonify({"error": "Already applying a change"}), 409

        try:
            candidate_overrides = copy.deepcopy(state.overrides)
            candidate_overrides.names.set_field_names(script_name, field_key, scoped)
            from alias_admin import rebuild_tools
            hass_info = state.hass_info
            all_tools = rebuild_tools(hass_info, state.all_tools, candidate_overrides.names)
            _apply_candidate(state, hass_info, all_tools, candidate_overrides)
        except Exception:  # pylint: disable=broad-except
            _LOGGER.error("Failed to apply field names")
            return jsonify({"error": "Could not apply changes"}), 500
        finally:
            state.reload_lock.release()

        return jsonify({"num_overridden": len(scoped)})

    @flask_app.route("/names", methods=["POST"])
    def names_apply() -> ResponseReturnValue:
        """Replace name overrides, then rebuild the tools and model prefix.

        Names feed the enums, which are built while reading Home Assistant, so
        this re-reads it rather than trying to patch the tools in place.
        """
        if not state.recognizer.ready:
            return jsonify({"error": "Model is still loading"}), 503

        body = request.get_json(silent=True) or {}
        changes = body.get("names")
        if not isinstance(changes, dict):
            return jsonify({"error": "No names given"}), 400

        info = state.hass_info
        known: Dict[str, Set[str]] = {
            ENTITY: set(info.entities) | set(info.catalog_entities),
            AREA: set(info.areas),
            FLOOR: set(info.floors),
        }

        # Global edits must not erase the field-specific exceptions introduced
        # in 1.6. They are independent layers of the naming configuration.
        try:
            new_names = _replacement_global_names(state.overrides.names, changes, known)
        except ValueError as err:
            return jsonify({"error": str(err)}), 400

        if not state.reload_lock.acquire(blocking=False):
            return jsonify({"error": "Already applying a change"}), 409

        try:
            candidate_overrides = copy.deepcopy(state.overrides)
            candidate_overrides.names = new_names
            from alias_admin import rebuild_tools
            hass_info = state.hass_info
            all_tools = rebuild_tools(hass_info, state.all_tools, candidate_overrides.names)
            targeted = _apply_candidate(
                state, hass_info, all_tools, candidate_overrides
            )
        except Exception:  # pylint: disable=broad-except
            _LOGGER.error("Failed to apply name overrides")
            return jsonify({"error": "Could not apply changes"}), 500
        finally:
            state.reload_lock.release()

        return jsonify(
            {
                "num_overridden": sum(len(v) for v in new_names.by_kind.values()),
                "num_targeted": len(targeted),
            }
        )

    vosk_probe_lock = threading.Lock()

    @flask_app.route("/diagnostics/audio", methods=["GET", "POST"])
    def audio_debug():
        debug = getattr(getattr(state, "stt_runtime", None), "audio_debug", None)
        if debug is None:
            return jsonify(error="STT unavailable"), 503
        observers = getattr(state.stt_runtime, "observers", {})
        observer = getattr(state.stt_runtime, "observer", None) or observers.get("en")
        check = None
        if request.method == "POST":
            data = request.get_json(silent=True) or {}
            if not isinstance(data, dict):
                return jsonify(error="Invalid action"), 400
            action = data.get("action")
            item_id = data.get("id")
            if data == {"action": "check-vosk"}:
                if not observer or debug.epoch() or not vosk_probe_lock.acquire(blocking=False):
                    return jsonify(error="Vosk unavailable or busy"), 409
                try:
                    check = asyncio.run(observer.predict.probe())
                except Exception:
                    check = {"error": True}
                finally:
                    vosk_probe_lock.release()
            elif data == {"action": "trial"}:
                if state.stt_runtime.config.primary.kind != "wyoming" or not debug.start(trial=True):
                    return jsonify(error="Local STT and inactive debug required"), 409
            elif data == {"action": "end-trial"}:
                debug.end_trial()
            elif data == {"action": "start"}:
                debug.start()
            elif data == {"action": "stop"}:
                debug.stop()
            elif action == "compare" and isinstance(item_id, str):
                try:
                    engine = getattr(state.stt_runtime, "accelerator", None)
                    return jsonify(redact_content(debug.compare(item_id, engine)))
                except KeyError:
                    return jsonify(error="Sample expired"), 404
                except ValueError:
                    return jsonify(error="Replay unavailable"), 409
                except Exception:
                    return jsonify(error="Local decoder unavailable"), 503
            elif action == "delete" and isinstance(item_id, str):
                if not debug.delete(item_id):
                    return jsonify(error="Sample expired"), 404
            elif action == "annotate" and isinstance(item_id, str):
                reference = data.get("reference")
                if not isinstance(reference, str) or len(reference) > 400:
                    return jsonify(error="Invalid reference"), 400
                if not debug.annotate(item_id, reference.strip()):
                    return jsonify(error="Sample expired"), 404
            else:
                return jsonify(error="Invalid action"), 400
        snapshot = debug.snapshot()
        snapshot["observing"] = bool(observer)
        snapshot["simple_enabled"] = bool(getattr(state.stt_runtime, "active_languages", ()))
        snapshot["active_languages"] = sorted(getattr(state.stt_runtime, "active_languages", ()))
        if check is not None:
            snapshot["check"] = check
        return jsonify(redact_content(snapshot))

    @flask_app.get("/diagnostics/audio/<item_id>.wav")
    def audio_debug_clip(item_id):
        debug = getattr(getattr(state, "stt_runtime", None), "audio_debug", None)
        clip = debug.wav(item_id, boost=request.args.get("listen") == "boost") if debug else None
        if not clip:
            return jsonify(error="Sample expired"), 404
        return Response(clip, mimetype="audio/wav",
                        headers={"Cross-Origin-Resource-Policy": "same-origin"})

    @flask_app.get("/diagnostics")
    def diagnostics_page():
        diagnostics = getattr(state, "diagnostics", None)
        return render_template("diagnostics.html",
                               events=diagnostics.snapshot() if diagnostics else [],
                               enabled=bool(diagnostics and diagnostics.maximum))

    @flask_app.get("/diagnostics/pipeline.json")
    def hybrid_metrics():
        if not getattr(getattr(state, "diagnostics", None), "maximum", 0):
            return jsonify(error="Diagnostics disabled"), 404
        try:
            return jsonify(asyncio.run(pipeline_metrics(state.hass)))
        except Exception:
            return jsonify(error="Home Assistant pipeline timing unavailable"), 503

    @flask_app.get("/diagnostics.json")
    def diagnostics_json():
        diagnostics = getattr(state, "diagnostics", None)
        return jsonify(events=diagnostics.snapshot() if diagnostics else [])

    @flask_app.route("/health")
    def health() -> ResponseReturnValue:
        # Deliberately "ok" while the model is still loading: the first boot can
        # spend many minutes downloading it, and the container should not be
        # restarted for being slow. Use /status to see readiness.
        return {"status": "ok"}, 200

    @flask_app.route("/status")
    def status() -> ResponseReturnValue:
        return {"model_loaded": state.recognizer.ready}, 200

    @flask_app.route("/benchmark", methods=["GET"])
    def benchmark_page() -> ResponseReturnValue:
        return render_template("benchmark.html", max_passes=MAX_PASSES)

    @flask_app.route("/benchmark/run", methods=["POST"])
    def benchmark_run() -> ResponseReturnValue:
        if isinstance(state.recognizer, __import__("providers").ToolAdapter):
            return {"error": "Local model benchmark unavailable for this provider"}, 400
        if fixture is None:
            return {"error": fixture_error or "No benchmark fixture"}, 500
        if not state.recognizer.ready:
            return {"error": "Model is still loading"}, 503

        body = request.get_json(silent=True) or {}
        try:
            passes = int(body.get("passes", 3))
        except (TypeError, ValueError):
            passes = 3
        passes = max(1, min(MAX_PASSES, passes))

        _LOGGER.info("Running benchmark (passes=%s)", passes)
        # Serialize on the single model worker so a benchmark can't race a live
        # recognition request (the model is not thread-safe). Blocks live voice
        # handling for the benchmark's duration.
        future = state.llama_executor.submit(
            benchmark.run, state.recognizer, fixture, passes
        )
        result = future.result()
        return Response(json.dumps(result), mimetype="application/json")

    return flask_app


def run_web_server(flask_app: Flask, host: str, port: int) -> threading.Thread:
    def run_flask() -> None:
        logging.getLogger("werkzeug").setLevel(logging.ERROR)
        flask_app.run(host=host, port=port, use_reloader=False, use_debugger=False, debug=False)

    flask_thread = threading.Thread(target=run_flask, daemon=True)

    return flask_thread

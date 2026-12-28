"""Session-scoped planning and execution for Script Agent.

All state is process-local and expires after inactivity. A plan never calls HA.
Only handle() executes, while holding the session lock through the HA response.
"""
import asyncio
import copy
import json
import re
import threading
import time
from collections import OrderedDict, deque
from dataclasses import InitVar, dataclass, field
from types import SimpleNamespace
from typing import Any, Callable, Optional

from alias_language import is_alias_request, safe_alias
from request_phrasing import normalize_request
import voice_aliases as va
from diagnostics import measure, trace_turn
from fast_intents import LightFastPath, is_light_reference, light_repetition
from script_bindings import VARIANT
from named_devices import _CORRIDOR_GROUP, _CORRIDOR_MEMBERS, _MAIN_LIGHTS
import room_lights
import english_commands
import studio_white
import studio_palette
import light_levels
import studio_combo
import command_batch as batch
import status_queries
import inventory_commands as inventory
import catalog_planner
from home_extras import (LED_ENTITY, HomeExtra, agreed_clock_question, execute_home_extra,
                         home_extra_current_exposure, home_extra_exposed, recognize_home_extra)
from fast_temperature import AreaPrompt, area_fragment, explicit_degrees, recognize_temperature
from hass_api import ServiceAvailability, ServiceDispatchError, ServiceReceipt
from room_choice import RoomChoice, complete_temperature, room_choice
import room_heating as heating
from turn_context import (DISPATCH_MESSAGES, chat_text, conversation_history, last_command_reply,
                          model_actions, spoken_command)
from italian_dictionary import (Suggestion, agreed_heating, agreed_room_light,
                                disputed_heating_suggestion, disputed_light_question, is_cancel, off_question,
                                suggest_heating, suggest_light, uncertain_pronoun)
from providers import ProviderError, TerminalReply, chat_reply, route_request, redact_content, routing_alias_text
from tool_mapping import HomeGeometry, MappedCall
from stt import SttError, SttUnavailable, speech_language
from action_validation import (DirectLight, TemperatureCommand, _domains, _group_leaves, catalog_aliases, direct_light_request,
                               clarification_base, clarification_slots, compatible_correction,
                               corrected_command, correction_target_conflict, has_climate_qualifier, has_target_qualifier,
                               preserves_reading, qualified_clarification_target, repair_clarification_base,
                               resolve_mentions, starts_with_value, temperature_command, temperature_revision,
                               truncated_target_ids, uncertain_command, uses_individual_light_routes,
                               validate_proposals, words)


@dataclass
class Turn:
    user: str
    assistant: str
    kind: str = ""
    targets: tuple[str, ...] = ()
    actions: tuple[dict, ...] = ()
    corrected_user: Optional[str] = None
    command: str = ""
    outcome: str = ""


@dataclass(frozen=True)
class TemperatureContext:
    command: TemperatureCommand
    snapshot: tuple
    dry_run: bool
    satellite: Optional[dict]
    confirming: bool


@dataclass
class Session:
    max_turns: int
    touched: float
    history: deque = field(init=False)
    pending: Optional[str] = None
    pending_snapshot: Optional[tuple] = None
    pending_audio: Optional[str] = None
    pending_repeat: bool = False
    pending_light: bool = False
    pending_rooms: Optional[RoomChoice] = None
    pending_alias: Optional[va.PendingAlias | va.PendingDestination] = None
    suggestion: Optional[Suggestion] = None
    area_prompt: Optional[AreaPrompt] = None
    last_scope: Optional[tuple] = None
    fallback_used: bool = False
    require_full_command: bool = False
    listing: Optional[inventory.Listing] = None
    profile_prompt: Optional[tuple] = None
    profile_audio: Optional[tuple] = None
    profile_heat_question: Optional[tuple] = None
    temperature: Optional[TemperatureContext] = None
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    completed: OrderedDict = field(default_factory=OrderedDict)
    in_flight: dict = field(default_factory=dict)

    def __post_init__(self):
        self.history = deque(maxlen=self.max_turns)

    def record(self, user: str, assistant: str, kind: str = "",
               targets: tuple[str, ...] = (), actions: tuple[dict, ...] = (), *, command="", outcome=""):
        self.history.append(Turn(user, assistant, kind, targets, actions, command=command, outcome=outcome))

    def abandon_pending(self):
        """Keep the transcript while excluding unresolved turns from model context."""
        if self.pending:
            for turn in reversed(self.history):
                if turn.kind != "clarify":
                    break
                turn.kind = "abandoned"
        self.pending = None
        self.pending_snapshot = None
        self.pending_audio = None
        self.profile_audio = None
        self.pending_repeat = False
        self.pending_light = False
        self.pending_rooms = None
        self.pending_alias = None
        self.suggestion = None
        self.area_prompt = None
        self.fallback_used = False
        self.require_full_command = True

    def last_targets(self) -> tuple[str, ...]:
        if self.history and not self.require_full_command:
            turn = self.history[-1]
            if turn.kind in ("accepted", "action") and not turn.outcome:
                return turn.targets
        return ()


class SessionStore:
    def __init__(self, ttl: float = 900, max_turns: int = 12,
                 clock: Callable = time.monotonic, max_sessions: int = 256):
        if ttl <= 0 or max_turns < 1 or max_sessions < 1:
            raise ValueError("Invalid session limits")
        self.ttl, self.max_turns, self.clock = ttl, max_turns, clock
        self.max_sessions = max_sessions
        self.sessions: OrderedDict[str | tuple[str, tuple[str, ...]], Session] = OrderedDict()

    def get(self, key: str | tuple[str, tuple[str, ...]], on_evict: Optional[Callable] = None) -> Session:
        now = self.clock()
        for old_key, session in list(self.sessions.items()):
            if now - session.touched >= self.ttl and not session.lock.locked() and not session.in_flight:
                if on_evict:
                    on_evict(old_key, session)
                del self.sessions[old_key]
        session = self.sessions.get(key)
        if session is None:
            if len(self.sessions) >= self.max_sessions:
                victim = next((k for k, s in self.sessions.items()
                               if not s.lock.locked() and not s.in_flight), None)
                if victim is None:
                    raise RuntimeError("Too many active conversations")
                if on_evict:
                    on_evict(victim, self.sessions[victim])
                del self.sessions[victim]
            session = Session(self.max_turns, now)
            self.sessions[key] = session
        session.touched = now
        self.sessions.move_to_end(key)
        return session


@dataclass
class Flight:
    task: Optional[asyncio.Task] = None
    waiters: int = 0
    dispatched: bool = False
    abandoned: bool = False


@dataclass
class Plan:
    kind: str
    text: str = ""
    calls: list[MappedCall] = field(default_factory=list)
    issues: list[str] = field(default_factory=list)
    targets: tuple[str, ...] = ()
    results: list[dict] = field(default_factory=list)
    pending_text: Optional[str] = None
    source: str = ""
    stt: dict = field(default_factory=dict)
    temperature: InitVar[Optional[TemperatureCommand]] = None
    rooms: InitVar[Optional[RoomChoice]] = None
    command: InitVar[str] = ""
    suggestion: InitVar[Optional[Suggestion]] = None
    area_prompt: InitVar[Optional[AreaPrompt]] = None
    direct_light: InitVar[Optional[DirectLight]] = None

    def __post_init__(self, temperature, rooms, command, suggestion, area_prompt, direct_light):
        self._temperature = temperature
        self._rooms = rooms
        self._command = command
        self._suggestion = suggestion
        self._area_prompt = area_prompt
        self._direct_light = direct_light


_CANCEL = re.compile(
    r"^(?:no|non farlo|non farlo più|(?:annulla|cancella)(?:\s+(?:tutto|il comando|la richiesta))?|"
    r"lascia(?:\s+(?:stare|perdere))?|cancel(?:\s+(?:all|the command))?|never mind|stop)[.! ]*$",
    re.I,
)
_CONFIRM = re.compile(r"s[iì][.! ]*", re.I)
_LIGHT_NEEDS_ROOM = re.compile(r"(spegni|accendi)\s+(?:la\s+)?luce[.!]?", re.I)
_REFERENCE = re.compile(r"\b(?:mettila|mettilo|mettile|mettili|accendila|accendilo|spegnila|spegnilo|"
                        r"abbassala|alzala|portala|it|them)\b", re.I)
_NEW_REQUEST = re.compile(r"\b(?:accendi|spegni|metti|mettiamo|imposta|porta|regola|"
                          r"annulla|cancella|cancel|apri|chiudi|avvia|ferma|alza|abbassa|attiva|disattiva|"
                          r"blocca|sblocca|open|close|start|stop|quanto|come|cosa|"
                          r"perché|che|dimmi|ciao|grazie|parliamo|raccontami|voglio|vorrei|invece|hello|hi|thanks|talk|turn|set|what|how)\b", re.I)
_ALIAS_COMMAND = re.compile(
    r"^(?:accendi|spegni|metti|imposta|porta|regola|apri|chiudi|avvia|ferma|alza|abbassa|"
    r"attiva|disattiva|blocca|sblocca|(?:turn|switch) (?:on|off)|open|close|start|stop|set)\s+\S",
    re.I,
)


class KitchenLedCall(MappedCall):
    """Fixed switch operation. It can never become an arbitrary script call."""

    @property
    def script_id(self):
        return LED_ENTITY


def script_availability(state, call, direct_light=None):
    """Use validated selectors for checks without expanding the actual action."""
    if isinstance(call, KitchenLedCall):
        return ServiceAvailability(required=(LED_ENTITY,))
    if direct_light:
        return ServiceAvailability(required=(direct_light.light,))

    tool = state.tools[call.tool_id]
    groups = getattr(state.geometry, "group_members", {})
    info = getattr(state, "hass_info", None)
    light_script = _domains(tool) == {"light"}
    entities = None
    required = set()
    areas = []
    for field in tool.name_map:
        value = call.variables.get(field)
        if value is None:
            continue
        kind = tool.field_kinds.get(field)
        for target in value if isinstance(value, list) else (value,):
            if kind == "entity" or (not kind and "." in target):
                required.add(target)
                required.update(_group_leaves(target, groups))
            elif kind == "area" and light_script and info:
                if entities is None:
                    entities = {**info.catalog_entities, **info.entities}
                lights = tuple(entity_id for entity_id, entity in entities.items()
                               if entity.domain == "light" and entity.area_id == target)
                if lights:
                    areas.append(lights)
    pinned = ()
    if _CORRIDOR_GROUP in required:
        required.update(_CORRIDOR_MEMBERS)
        pinned = ((_CORRIDOR_GROUP, frozenset(_CORRIDOR_MEMBERS)),)
    return ServiceAvailability.with_light_groups(required=required, areas=tuple(areas),
                                                 pinned_groups=pinned, group_members=groups)


def _record_dispatch_failure(plan, call, issue):
    status = ("unknown" if issue == "service-error" else
              "unavailable" if issue in ("target-unavailable", "script-unavailable") else "failed")
    plan.results.append({"script": call.script_id, "status": status})
    plan.kind = "error"
    plan.text = DISPATCH_MESSAGES[issue]
    plan.issues.append(issue)


def _interrupts_alias(text, state, previous):
    return (isinstance(previous, va.PendingDestination) and not is_alias_request(text)
            and _ALIAS_COMMAND.match(text.strip()) and not safe_alias(text.strip().rstrip(".!"))
            and not uncertain_command(text)
            and not {"sì", "si", "yes", "conferma", "confermo"}.intersection(words(text))
            and bool(resolve_mentions(state, text)[0]))


def _short_answer(text: str) -> bool:
    return (len(text.split()) <= 6 and not _NEW_REQUEST.search(text)
            and not _REFERENCE.search(text) and "?" not in text)


def _clarification_answer(text: str, state: Any, *, pending_light=False) -> bool:
    """Accept short, recognizable answers without carrying a command into a new topic."""
    if (len(text.split()) > 12 or _NEW_REQUEST.search(text)
            or _REFERENCE.search(text) or uncertain_command(text)):
        return False
    if pending_light and (_CONFIRM.fullmatch(text.strip())
                          or re.fullmatch(r"la luce in [\w ]+[.!]?", text.strip(), re.I)):
        return True
    return qualified_clarification_target(state, text)


def _restates_action(pending: str, text: str) -> bool:
    if uncertain_command(text) or _REFERENCE.search(text):
        return False
    before, after = clarification_base(pending), clarification_base(text)
    return bool(before and after and before.split()[0] == after.split()[0])


def _acknowledgment(text):
    return bool(re.match(
        r"(?:s[iì]|yes|confermo|conferma|va bene|d accordo|ok(?:ay)?|okei|"
        r"certo|esatto|perfetto|giusto|ricevuto|of course|all right)(?: |$)",
        " ".join(words(text))))


def _safe_reading(state, text, language):
    return not (recognize_home_extra(text, language) or batch.split(text, language) is not None
                or studio_palette.mentions_color(text) or light_levels.reserved(state, text)
                or uncertain_command(text) or _CANCEL.fullmatch(text.strip())
                or is_cancel(text, language) or _acknowledgment(text) or "?" in text
                or is_alias_request(text) or route_request(text) == "chat"
                or _REFERENCE.search(text))


def _repeat_intent(state, readings, language):
    """Keep only an agreed action as a guard for a possible second reading."""
    first, second = readings
    if not all(_safe_reading(state, t, language) for t in readings):
        return None
    base = clarification_base(first)
    if (not base or not _restates_action(first, second)
            or not compatible_correction(state, first, second, guard_prefix=True)):
        return None
    return base


def _audio_anchor(state, text, language, *, disputed=False):
    base = clarification_base(text)
    if not base or not _safe_reading(state, text, language):
        return False
    return (clarification_slots(state, text) is not None
            or (disputed and bool(truncated_target_ids(state, text)))
            or bool(_ALIAS_COMMAND.match(text.strip()) and (
                " " in base or has_target_qualifier(text) or resolve_mentions(state, text)[0])))


def _related_audio(state, session, previous, current, text, language, rooms=None):
    """Require a compatible device answer or a restatement grounded in the local catalog."""
    if not session.pending or session.suggestion or session.fallback_used:
        return False
    if previous and previous.language and previous.language != speech_language(language):
        return False
    disagreement = previous.disagreement if previous else None
    initial = disagreement.readings if disagreement else (session.pending,)
    if not all(_audio_anchor(state, reading, language, disputed=bool(disagreement)) for reading in initial):
        return False
    disputed = bool(current and current.disagreement)
    answers = current.disagreement.readings if disputed else (text,)
    rooms = rooms or session.pending_rooms
    choice = rooms if not disagreement and not disputed else None
    if correction_target_conflict(state, (*initial, *answers), room_choice=choice):
        return False
    for answer in answers:
        repeated = choice and choice.contains_unresolved_name(answer)
        if (not _safe_reading(state, answer, language)
                or not all(compatible_correction(state, first, answer, guard_prefix=not repeated)
                           for first in initial)):
            return False
        if _clarification_answer(answer, state) or (rooms and rooms.repeats_name(answer)):
            continue
        if not _restates_action(session.pending, answer):
            return False
        slots = clarification_slots(state, answer)
        if slots and (any(slots) or has_target_qualifier(answer)):
            continue
        if not (disputed and truncated_target_ids(state, answer)):
            return False
    return True


def _target_confirmation(language):
    if speech_language(language) == "en":
        return "I heard different names. Can you confirm the room or device by repeating the full command?"
    return "Ho sentito nomi diversi. Puoi confermare la stanza o il dispositivo ripetendo il comando completo?"


async def _transcribe_pair(runtime, conversation_id, turns, language):
    provider = runtime.config.fallback
    try:
        corrected, timings = await runtime.correct(conversation_id, turns, language)
    except SttUnavailable:
        if not (runtime.accelerator and provider.clarify_disagreement
                and runtime.config.primary.kind == "wyoming"):
            raise
        # One local recovery on outage. Never retry a rejected interpretation.
        provider = runtime.config.primary
        corrected, timings = await runtime.correct(conversation_id, turns, language, local=True)
    return {"corrected": corrected, "provider": provider.kind, "latency_ms": timings}


def _clarification_conflict(stt=None, *, language=None, target=False) -> Plan:
    if target:
        text = _target_confirmation(language)
    elif speech_language(language) == "en":
        text = "I heard conflicting instructions. Can you confirm the full command?"
    else:
        text = "Ho capito indicazioni diverse. Puoi confermare il comando completo?"
    return Plan("reply", text, issues=["clarification-conflict"], stt=stt or {})


def _temperature_question(state: Any, text: str, language=None) -> Optional[Plan]:
    lower = text.casefold()
    if not any(unit in lower for unit in ("gradi", "degree", "°", "℃")):
        return None
    slots = clarification_slots(state, text)
    if slots:
        mentions, units = slots
        if not mentions and "degrees" in units:
            degrees = str(units["degrees"][0]).removesuffix(".0")
            question = (f"Which room should I set to {degrees} degrees?" if speech_language(language) == "en"
                        else f"In quale stanza vuoi impostare {degrees.replace('.', ',')} gradi?")
            return Plan("clarify", question,
                        issues=["missing-target"], pending_text=(
                            text if has_target_qualifier(text) else clarification_base(text)))
    return None


def _speech_question(state, session, readings, language, snapshot, scope, turn_id, was_pending,
                     suggestion=None, target_conflict=False):
    """Ask once, and never construct a device command from the two alternatives."""
    session.abandon_pending()
    english = speech_language(language) == "en"
    if any(_CANCEL.fullmatch(t.strip()) or is_cancel(t, language) for t in readings):
        return Plan("cancelled", "Okay, cancelled." if english else "Va bene, annullato.")
    if target_conflict:
        session.pending_repeat = not was_pending
        question = _target_confirmation(language)
        session.record("", question, "ignored")
        return Plan("reply" if was_pending else "clarify", question,
                    issues=["stt-disagreement"], source="parakeet")
    if was_pending:
        return Plan("reply", "I missed your answer. Please repeat the full command." if english else
                    "Non ho capito la risposta. Ripeti il comando per intero.",
                    issues=["stt-disagreement"])
    if suggestion:
        # Keep the alternatives out of the parser and the conversation history.
        # Only a later explicit confirmation can revalidate the canonical command.
        session.pending = "[Audio poco chiaro]"
        session.suggestion = suggestion
        session.pending_snapshot = snapshot
        session.last_scope = scope
        session.require_full_command = False
        session.record("", suggestion.question, "ignored")
        return Plan("clarify", suggestion.question, source="dictionary", pending_text=session.pending,
                    issues=["stt-disagreement"], suggestion=suggestion)
    intent = _repeat_intent(state, readings, language)
    session.pending_repeat = True
    plan = Plan("clarify", "I didn't catch that. Can you repeat the full command?" if english else
                "Non ho capito bene. Puoi ripetere per intero?",
                issues=["stt-disagreement"], source="parakeet")
    if intent:
        session.pending = intent
        session.pending_audio = turn_id
        session.pending_snapshot = snapshot
        session.last_scope = scope
        # Equivalent quantities (e.g. 22 / ventidue) with no spoken room
        # can use the normal local clarification without a full repetition.
        questions = [_temperature_question(state, t, language) for t in readings]
        if (all(q and q.pending_text for q in questions)
                and questions[0].text == questions[1].text
                and not any(has_target_qualifier(t) for t in readings)):
            plan = questions[0]
            session.pending_repeat = False
            session.require_full_command = False
        elif not english:
            plan.text = "Non ho capito bene. Puoi ripetere il comando completo?"
    session.record("", plan.text, "ignored")
    return plan


def _labels(session: Session, state: Any) -> list[str]:
    labels = []
    for target in session.last_targets():
        candidates = {
            label for tool in state.tools.values()
            for mapping in tool.name_map.values()
            for label, ids in mapping.items() if target in ids
        }
        if candidates:
            labels.append(min(candidates, key=lambda label: (len(label), label.casefold())))
    return labels


class ConversationCoordinator:
    def __init__(self, state: Any, store: Optional[SessionStore] = None):
        self.state = state
        self.store = store or SessionStore()
        self.light_path = LightFastPath()
        if not hasattr(state, "configuration_lock"):
            state.configuration_lock = threading.Lock()
            state.configuration_revision = 0
        self.dispatch_lock = asyncio.Lock()
        # Only the local model's color values, never actions or target bindings.
        self._shade_cache = OrderedDict()

    def _snapshot(self):
        return (id(self.state.tools), id(self.state.geometry),
                self.state.configuration_revision)

    def _current(self, snapshot):
        rebuilding = getattr(self.state, "model_rebuilding", None)
        return self._snapshot() == snapshot and not (rebuilding and rebuilding.is_set())

    def _catalog(self):
        return SimpleNamespace(tools=self.state.tools, geometry=self.state.geometry,
                               hass_info=getattr(self.state, "hass_info", None),
                               overrides=getattr(self.state, "overrides", None),
                               assist_index=getattr(self.state, "assist_index", None),
                               configuration_revision=self.state.configuration_revision)

    def _session(self, conversation_id, origin=(), satellite=None):
        # The raw device and satellite references survive failed HA lookups.
        if not any(origin) and satellite:
            origin = (getattr(satellite, "device_id", None) or "",
                      getattr(satellite, "entity_id", None) or "")
        key = (conversation_id, tuple(origin)) if any(origin) else conversation_id
        runtime = getattr(self.state, "stt_runtime", None)
        discard_audio = None
        if runtime:
            def discard_audio(key, session):
                audio_session = key[0] if isinstance(key, tuple) else key
                runtime.vault.discard(audio_session, session.pending_audio)
        return self.store.get(key, on_evict=discard_audio)

    def _script_request(self, text, language):
        """Check identifiers that would disappear when rewriting a request."""
        command = normalize_request(text, language)
        if command == text or speech_language(language) != "it":
            return command
        if "aspiratore" in text.casefold() and "ventola" in command:
            aliases = catalog_aliases(self._catalog())
            for name in ("aspiratore", "aspiratore bagno", "aspiratore del bagno", "aspiratore in bagno"):
                if aliases.get(tuple(name.split()), set()) - {"switch.ventola_bagno"}:
                    return None
        if heating.control_request(command):
            route = heating.heating_match(self._catalog(), command, language)
            if route and sum(area == route.target and entity.startswith("climate.")
                             for entity, area in self.state.geometry.entity_areas.items()) > 1:
                return None
        return command

    async def _catalog_route(self, session, raw, text, lang, satellite, scope, extra, listing=None):
        if (not catalog_planner.eligible(self.state, raw, lang, session, extra, listing)
                or is_alias_request(raw) or _CANCEL.fullmatch(raw.strip())
                or is_cancel(raw, lang) or batch.YES.fullmatch(raw.strip())):
            return None
        if catalog_planner.veto(raw):
            return catalog_planner.stopped(lang)
        if lang == "it" and _LIGHT_NEEDS_ROOM.fullmatch(text) and uses_individual_light_routes(self._catalog()):
            return Plan("clarify", "In quale stanza?", issues=["missing-target"],
                        source="room-light", pending_text=text)
        if lang == "it" and heating.radiator_only(text):
            return None  # Keep the existing satellite and room clarification path.
        if lang == "it":
            level = light_levels.parse(text)
            if level and (not level.name or level.percent == 0):
                return None  # The local route handles contextual levels and zero as off.
            combo = studio_combo.parse(text)
            shade = combo.shade if combo else studio_palette.description(text)
            if shade and shade not in studio_palette.PALETTE:
                return None  # Free-form shades have their own guarded interpreter.
        if (_REFERENCE.search(text) and session.history) or last_command_reply(text, session.history):
            return None
        if catalog_planner.mode(self.state) == "fallback":
            if extra:
                return extra
            local = await self._compound(text, lang, satellite, scope, listing)
            if local is None:
                local = await self._batch_item(text, lang, satellite, scope)
            if local and local.kind in ("action", "error", "accepted"):
                return local
        candidate = await catalog_planner.script_plan(self, session, raw, lang, satellite, scope)
        if isinstance(candidate, Plan) and candidate.kind == "clarify":
            question = _temperature_question(self.state, text, lang)
            if question and not uncertain_command(raw):
                return question
        return candidate

    async def plan(self, conversation_id: str, text: str, language: str,
                   satellite=None) -> Plan:
        """Inspect the current session and propose an action without executing it."""
        session = self._session(conversation_id, satellite=satellite)

        async def inspect(text):
            if getattr(self.state, "home_profile", {}).get("active"):
                return await self._profile_turn(session, text, speech_language(language), self._snapshot(), True)
            previous = session.pending_alias
            if is_alias_request(text) or (previous and not _interrupts_alias(text, self.state, previous)):
                return await self._alias_turn(None, text, language, conversation_id, None,
                                              None, True, self._snapshot(), previous, None)
            satellite_variable = satellite.as_script_variable(language) if satellite else None
            raw = text
            text = self._script_request(text, language)
            if text is None:
                return Plan("clarify", "Quale dispositivo intendi?", issues=["ambiguous-target"])
            extra = recognize_home_extra(text, language, self.state)
            if catalog_planner.mode(self.state) != "standard":
                candidate = await self._catalog_route(session, raw, text, speech_language(language),
                                                      satellite, (self._snapshot(), True, satellite_variable), extra)
                if isinstance(candidate, Plan):
                    return candidate
                if isinstance(candidate, HomeExtra):
                    extra = candidate
            if extra:
                return await self._home_extra(extra, self._snapshot(), True)
            compound = await self._compound(text, language, satellite,
                                             (self._snapshot(), True, satellite_variable))
            if compound:
                return compound
            level = self._level_turn(session, text, language, satellite,
                                     (self._snapshot(), True, satellite_variable))
            if level:
                return level
            area_plan = self._area_turn(session, session.area_prompt, text, language, satellite,
                                        (self._snapshot(), True, satellite_variable))
            if area_plan:
                return area_plan
            followup = self._plan_temperature(session, session.temperature, text, True,
                                              satellite_variable)
            return followup or await self._plan(session, text, language, satellite)

        async with session.lock:
            return await trace_turn(self.state, "tester", lambda: inspect(text))

    def _level_turn(self, session, text, language, satellite, scope):
        if (not light_levels.enabled(self.state)
                or (language or "").lower().replace("_", "-").split("-")[0] != "it"):
            return None
        previous = session.history[-1] if session.history and session.last_scope == scope else None
        request = light_levels.parse(text)
        if not request and previous and previous.kind == "clarify" and session.pending:
            pending = light_levels.parse(session.pending)
            name = light_levels.lamp_name(text)
            if pending and not pending.name and name:
                text = f"{text.strip().rstrip('.!')} al {pending.percent}%"
                request = light_levels.parse(text)
        if not request:
            if not light_levels.candidate(text) or route_request(text) == "chat":
                return None
            if studio_palette.mentions_color(text):
                message = "Per lo Studio indica un solo colore e una luminosità dall’uno al cento per cento."
            else:
                message = "Indica una sola luce regolabile e una percentuale intera da zero a cento."
            return Plan("clarify", message, issues=["invalid-light-level"])
        if not request.name:
            name = None
            if (previous and previous.kind in ("accepted", "action") and len(previous.actions) == 1
                    and not session.pending and not session.require_full_command):
                name = light_levels.previous_name(previous.targets)
            if not name:
                return Plan("clarify", f"Quale luce vuoi regolare al {request.percent}%?",
                            pending_text=f"{request.percent}%", issues=["missing-target"],
                            source="light-level")
            text = f"{name} al {request.percent}%"
            request = light_levels.parse(text)
        catalog = self._catalog()
        result = light_levels.resolve(catalog, request)
        if not result:
            return Plan("clarify", "Non riesco a verificare quella luce. Quale luce vuoi regolare?",
                        issues=["invalid-light-level"])
        target, proposal = result
        plan = self._validate(catalog, text, [proposal], satellite, language, (target,), None)
        if plan.kind == "action":
            plan._command = request.spoken
            plan.source = "light-level"
        return plan

    async def _studio_color(self, text, shade, language, satellite, combo=None):
        catalog = self._catalog()
        snapshot = self._snapshot()
        hs = studio_palette.PALETTE.get(shade)
        interpreted = hs is None
        if interpreted:
            config = getattr(self.state, "provider_config", None)
            llm = getattr(self.state.recognizer, "llm", None)
            if config and config.tools.kind == "gemma" and llm is not None and self._current(snapshot):
                key = (snapshot, shade)
                hs = self._shade_cache.get(key)
                if hs is None:
                    try:
                        with measure("tools", "gemma"):
                            future = self.state.llama_executor.submit(studio_palette.interpret, llm, shade)
                            hs = await asyncio.wait_for(asyncio.wrap_future(future), timeout=8)
                    except Exception:
                        hs = None
                    if hs is not None:
                        self._shade_cache[key] = hs
                        if len(self._shade_cache) > 32:
                            self._shade_cache.popitem(last=False)
            if not self._current(snapshot):
                return Plan("error", "La configurazione è cambiata. Riprova.",
                            issues=["configuration-changed"])
            if hs is None:
                return Plan("clarify", "Puoi ripetere il comando con un colore preciso per lo Studio?",
                            issues=["unclear-color"])
        proposal = studio_combo.proposal(combo, hs) if combo else studio_palette.proposal(hs)
        plan = self._validate(catalog, text, [proposal], satellite,
                              language, (), None, interpreted_hs=hs if interpreted else None)
        if plan.kind == "action":
            plan._command = f"Imposta la luce dello Studio sul colore {shade}"
            plan.source = "studio-color-gemma" if interpreted else "studio-color"
            if combo:
                plan._command += f" al {combo.percent}%"
                plan.source = "studio-combo"
        else:
            plan.text = "Non riesco a verificare la lampadina dello Studio per impostare il colore."
        return plan

    async def _combo_plan(self, text, combo, language, satellite):
        if combo.shade:
            return await self._studio_color(text, combo.shade, language, satellite, combo)
        plan = self._validate(self._catalog(), text, [studio_combo.proposal(combo)],
                              satellite, language, (), None)
        if plan.kind == "action":
            plan.source = "studio-combo"
            plan._command = (f"Imposta la luce dello Studio su {batch._WHITE[combo.kelvin]} "
                             f"al {combo.percent}%")
        return plan

    async def _home_extra(self, request, snapshot, dry_run, flight=None, expected_action=None,
                          expected_revision=None, session=None, scope=None):
        """Keep list items and measurements out of model history and web run tokens."""
        write = request.kind in ("led", "shopping_add", "shopping_complete")
        if expected_action is not None:
            return Plan("error", "Ripeti l’anteprima.", issues=["approved-action-changed"],
                        source="home-extra")
        if dry_run or not write:
            result = await execute_home_extra(self.state, request, dry_run=dry_run)
        else:
            async with self.dispatch_lock:
                lock = self.state.configuration_lock
                if not lock.acquire(blocking=False):
                    return _clarification_conflict()
                try:
                    if (flight.abandoned or not self._current(snapshot) or
                            (expected_revision is not None and
                             self.state.configuration_revision != expected_revision)):
                        return _clarification_conflict()
                    flight.dispatched = True
                    result = await execute_home_extra(self.state, request,
                                                      can_send=lambda: not flight.abandoned)
                finally:
                    lock.release()
        kind = ("reply" if result.issue or not write else "action" if dry_run else "accepted")
        plan = Plan(kind, result.text, source="home-extra",
                    issues=[result.issue] if result.issue else [],
                    targets=(request.target,) if request.target and not result.issue else ())
        if (request.kind == "status" and result.listed and session is not None
                and not dry_run and self._current(snapshot)):
            lang, category = request.value.split("/")
            session.listing = inventory.Listing(scope, self.store.clock() + 60, lang, category, result.listed)
            plan._listen_for_followup = True
        if write and not dry_run and (not result.issue or result.issue == "service-error"):
            plan.results.append({"script": request.target,
                                 "status": "unknown" if result.issue else "accepted"})
        return plan

    async def _english_setting(self, text, language, satellite, scope):
        catalog = self._catalog()
        heat = english_commands.temperature(catalog, text)
        if heat:
            return self._validate(catalog, heat.text, [heat.proposal], satellite, language, (), heat)
        setting = english_commands.lamp_setting(catalog, self.light_path, text)
        if not setting:
            return None
        command, target = setting
        # The Italian adapters enforce hardware limits and select just one script.
        plan = await self._batch_item(command, "it", satellite, scope)
        if plan and plan.kind == "action" and plan.targets == (target,):
            plan.text = "Preview — " + text.rstrip(".!") + "."
            return plan
        return Plan("clarify", "Which light and setting did you mean?", issues=["invalid-light-level"])

    async def _batch_item(self, text, language, satellite, scope):
        """Resolve a complete clause without history, generic chat or model tool calls."""
        text = self._script_request(text, language)
        if text is None:
            return None
        if speech_language(language) == "en":
            setting = await self._english_setting(text, language, satellite, scope)
            if setting:
                return setting
            catalog = self._catalog()
            _, match = english_commands.resolve(catalog, self.light_path, text)
            return (self._validate(catalog, match.text, [match.proposal], satellite, language, (), match)
                    if match else None)
        combo = studio_combo.parse(text)
        if combo:
            return await self._combo_plan(text, combo, language, satellite)
        extra = recognize_home_extra(text, language)
        if extra:
            if extra.kind != "led" or not home_extra_exposed(self.state, extra):
                return None
            call = KitchenLedCall("kitchen_led", {"action": extra.value})
            return Plan("action", calls=[call], targets=(LED_ENTITY,), source="kitchen-led")
        isolated = Session(1, self.store.clock())
        level = self._level_turn(isolated, text, language, satellite, scope)
        if level:
            return level
        if studio_white.preset(text) is not None or studio_palette.description(text):
            return await self._plan(isolated, text, language, satellite)
        catalog = self._catalog()
        match = (heating.heating_match(catalog, text, language)
                 or self.light_path.recognize(catalog, text, language)
                 or recognize_temperature(catalog, text, language))
        if match:
            plan = self._validate(catalog, match.text, [match.proposal], satellite, language, (), match)
            return plan
        return None

    def _inventory_light(self, item, satellite):
        catalog = self._catalog()
        if item.key == LED_ENTITY:
            if home_extra_exposed(self.state, HomeExtra("led", LED_ENTITY, "off")):
                return Plan("action", calls=[KitchenLedCall("kitchen_led", {"action": "off"})],
                            targets=(LED_ENTITY,), source="kitchen-led")
            return None
        for label in inventory.light_names(catalog, item.key):
            match = self.light_path.recognize(catalog, "spegni " + label, "it")
            if not match:
                continue
            plan = self._validate(catalog, match.text, [match.proposal], satellite, "it", (), match)
            if plan.kind != "action" or len(plan.calls) != 1 or len(plan.targets) != 1:
                continue
            if plan._direct_light:
                if plan._direct_light.light == item.key and plan._direct_light.level == 0:
                    return plan
            elif plan.targets == (item.key,) and plan.calls[0].variables.get("action") == "off":
                return plan
        return None

    def _inventory_heat(self, room, action, satellite, singular_radiator):
        catalog = self._catalog()
        tool = catalog.tools.get(heating.CONTROL)
        if not tool or room not in heating.ROOMS or room not in catalog.hass_info.areas:
            return None
        verb = "accendi" if action == "on" else "spegni"
        # Preserve the single-device validation for each room of a spoken list.
        noun = "termosifone" if singular_radiator else "riscaldamento"
        for name, ids in tool.name_map.get("stanza", {}).items():
            if list(ids) != [room]:
                continue
            match = heating.heating_match(catalog, f"{verb} il {noun} in {name}", "it")
            if not match or match.target != room:
                continue
            plan = self._validate(catalog, match.text, [match.proposal], satellite, "it", (), match)
            if (plan.kind == "action" and len(plan.calls) == 1 and plan.targets == (room,)
                    and plan.calls[0].tool_id == heating.CONTROL
                    and plan.calls[0].variables == {"stanza": room, "action": action, **(
                        {"satellite": satellite.as_script_variable("it")} if satellite else {})}):
                return plan
        return None

    async def _inventory_plan(self, request, language, satellite, scope, listing):
        lang = inventory.language_id(language)
        en = lang == "en"

        def stop(it, english):
            return Plan("reply", english if en else it, issues=["inventory-selection"], source="inventory")

        rejected = stop("Non posso verificare tutti i destinatari. Nessun comando inviato.",
                        "I can't verify every target. No commands were sent.")
        missing = stop("Mi serve un elenco recente nella stessa chat. Chiedimi quali luci o termosifoni sono accesi.",
                       "Ask me which lights or radiators are on first, in this chat.")
        if request.kind == "invalid":
            return rejected
        selected = ()
        rooms = []
        unavailable = []
        kind = "lights"
        if request.kind == "follow":
            if (not listing or listing.expires <= self.store.clock() or listing.scope != scope
                    or lang != listing.lang or request.reference and
                    request.reference != ("lights" if listing.kind == "lights" else "heat")):
                return missing
            kind = listing.kind
            selected = listing.items
            if request.rooms:
                selected = inventory.select(self.state, selected, request.rooms[0], kind == "lights")
                if not selected:
                    return stop("Non trovo una sola corrispondenza nell’elenco. Specifica il dispositivo.",
                                "I can't match exactly one device in the list. Please name it.")
        if request.kind in ("both", "lights", "follow"):
            try:
                report = await status_queries.read_status(self.state, kind, lang, LED_ENTITY)
            except Exception:
                return rejected
            if request.kind == "follow":
                if not set(selected).issubset(report.items):
                    return stop("L’elenco è cambiato. Chiedimi di aggiornarlo.",
                                "The list has changed. Ask me to refresh it.")
            else:
                selected = report.items
                unavailable = report.unknown
                if not selected and request.kind == "lights":
                    return Plan("reply", report.text, source="inventory")
        if kind != "lights":
            rooms = [item.area for item in selected]
            if any(item.room_count != 1 for item in selected):
                return rejected
        if request.kind in ("heat", "both"):
            tool = self.state.tools.get(heating.CONTROL)
            if not tool:
                return rejected
            offered = set(tool.field_targets.get("stanza", ())) & heating.ROOMS
            if not offered:
                return rejected
            if request.rooms:
                for label in request.rooms:
                    resolved = inventory.resolve_rooms(self.state, tool, label, offered)
                    if not resolved:
                        return stop(f"Non posso verificare il riscaldamento in {label}. Nessun comando inviato.",
                                    f"I can't verify heating in {label}. No commands were sent.")
                    rooms.extend(resolved)
            else:
                rooms = sorted(offered)
        if len(set(rooms)) != len(rooms):
            return rejected
        plans = []
        if kind == "lights":
            plans.extend(self._inventory_light(item, satellite) for item in selected)
        plans.extend(self._inventory_heat(room, request.action, satellite, request.singular_radiator)
                     for room in rooms)
        if not plans or any(p is None for p in plans):
            return rejected
        result = self._assemble_batch(plans, None, scope, rejected, lang)
        if result.kind == "action":
            result._command, result._verified_reply, result._unverified_reply = inventory.response(
                selected if kind == "lights" else (), rooms, self.state, lang, request.action)
            result.text = ("Preview. " if en else "Simulazione. ") + result._command + "."
            result._inventory = (kind, lang, selected)
            result._unknown = unavailable
            if unavailable:
                result.text += status_queries.warning(unavailable, lang)
        return result


    async def _compound(self, text, language, satellite, scope, listing=None):
        lang = speech_language(language)
        request = inventory.parse(text, language)
        if request and not batch.has_next_command(text, language):
            return await self._inventory_plan(request, language, satellite, scope, listing)
        if lang == "it":
            combo = studio_combo.parse(text)
            if combo:
                return await self._combo_plan(text, combo, language, satellite)
        parts = batch.split(text, language)
        if parts is None:
            if request:
                return Plan("clarify", "Please repeat the commands separately." if lang == "en"
                            else "Puoi ripetere i comandi separatamente?", issues=["incomplete-batch"])
            if lang == "en":
                return await self._english_setting(text, language, satellite, scope)
            return None
        if lang == "it" and "," in text:
            # ASR may insert a pause inside a two-word room name.
            choice = self._room_question(self._catalog(), text, language, satellite)
            if choice:
                return choice
        rejected = Plan("clarify", "Could you repeat the commands separately?" if lang == "en" else
                        "Non ho capito tutti i comandi. Puoi ripeterli separatamente?",
                        issues=["incomplete-batch"], source="batch")
        if not parts:
            return rejected
        # Only a final, independently authorized read may follow validated writes.
        reading = recognize_home_extra(parts[-1], language, self.state)
        if reading and reading.kind in ("sensor", "status"):
            if reading.kind == "sensor" and not home_extra_exposed(self.state, reading):
                return rejected
            parts = parts[:-1]
        else:
            reading = None
        expanded, expected = batch.shared_room(parts)
        items = [await self._batch_item(part, language, satellite, scope) for part in expanded]
        result = self._assemble_batch(items, expected, scope, rejected, lang)
        if reading and result.kind == "action":
            result._following_read = reading
            result.text += (" Then read the requested status." if lang == "en"
                            else " Poi leggi lo stato richiesto.")
        return result

    def _assemble_batch(self, items, expected, scope, rejected, lang="it"):
        plans, labels, used = [], [], set()
        for index, plan in enumerate(items):
            if not plan or plan.kind != "action" or len(plan.calls) != 1 or len(plan.targets) != 1:
                return rejected
            label = batch.describe(plan, lang)
            target = plan._direct_light.light if plan._direct_light else plan.targets[0]
            if expected and target != expected[index]:
                return rejected
            try:
                members = _group_leaves(target, getattr(self.state.geometry, "group_members", {}))
            except ValueError:
                return rejected
            tool_id = plan.calls[0].tool_id
            if tool_id in heating.HEATING_TOOLS:
                members = {(tool_id, target)}
            if not label or not members or members & used:
                return rejected
            used.update(members)
            labels.append(label)
            plans.append(plan)
        if not self._current(scope[0]):
            return _clarification_conflict()
        summary = batch.joined(labels, lang)
        result = Plan("action", ("Preview. " if lang == "en" else "Simulazione. ") + summary.capitalize() + ".",
                      calls=[p.calls[0] for p in plans],
                      targets=tuple(p.targets[0] for p in plans),
                      command=summary, source="batch-run")
        result._routes = tuple(p._direct_light for p in plans)
        result._labels = tuple(labels)
        return result

    async def _plan(self, session: Session, text: str, language: str, satellite=None) -> Plan:
        text = text.strip()
        english = (language or "").lower().replace("_", "-").split("-")[0] == "en"
        if english and not session.pending:
            if re.fullmatch(r"(?:what time is it|what's the time|what day is it|what's the date)[?]?", text, re.I):
                try:
                    stamp = await self.state.hass.get_local_time()
                except Exception:
                    return Plan("reply", "The Home Assistant clock is unavailable.", issues=["clock-unavailable"])
                pattern = "%H:%M" if "time" in text.lower() else "%A, %B %d, %Y"
                return Plan("reply", stamp.strftime(pattern), source="clock")
            if re.search(r"\b(?:do not|don't|don’t|never|not|unless|without)\b", text, re.I):
                return Plan("reply", "No action taken.", issues=["negated-or-conditional"])
            catalog = self._catalog()
            requested, match = english_commands.resolve(catalog, self.light_path, text)
            if requested:
                if not match:
                    return Plan("clarify", "Which room and device did you mean?", issues=["ambiguous-target"])
                plan = self._validate(catalog, match.text, [match.proposal], satellite, language, (), match)
                plan.text = ("Preview — " + text.rstrip(".!").lower() + "." if plan.kind == "action"
                             else "Please specify the device and action.")
                return plan
        if _CANCEL.fullmatch(text) or is_cancel(text, language):
            return Plan("cancelled", "Okay, cancelled." if english else "Va bene, annullato.")
        if not session.pending and batch.YES.fullmatch(text):
            return Plan("reply", "Non ci sono comandi da confermare.", source="batch")
        recap = last_command_reply(text, session.history)
        if recap:
            return Plan("reply", recap, source="history")
        if uncertain_command(text) and clarification_base(text):
            return Plan("reply", "Puoi formulare un comando esplicito?",
                        issues=["negated-or-conditional"])
        italian = (language or "").lower().replace("_", "-").split("-")[0] == "it"
        shade = studio_palette.description(text)
        if shade and italian:
            return await self._studio_color(text, shade, language, satellite)
        white = studio_white.preset(text)
        if white is not None and italian:
            catalog = self._catalog()
            plan = self._validate(catalog, text, [studio_white.proposal(white)], satellite, language, (), None)
            if plan.kind == "action":
                plan._command = f"Imposta la luce dello Studio a {white} kelvin"
                plan.source = "studio-white"
            else:
                plan.text = "Non riesco a verificare la lampadina dello Studio per impostare il bianco."
            return plan
        if (italian and studio_palette.mentions_color(text)
                and {"luce", "lampada", "scrivania"}.intersection(words(text))
                and not is_alias_request(text) and route_request(text) != "chat"):
            return Plan("clarify", "Puoi ripetere il comando indicando una sola luce e un colore?",
                        issues=["unclear-color"])
        if session.require_full_command and not session.pending and _short_answer(text):
            return Plan("reply", "Can you repeat the full command?" if english else
                        "Puoi ripetere il comando completo?",
                        issues=["no-pending-command"])
        if (not session.pending and safe_alias(text.rstrip(".!"))
                and tuple(words(text)) in catalog_aliases(self.state)):
            return Plan("reply", "Can you say the full command?" if english else
                        "Puoi indicare il comando completo?", issues=["no-pending-command"])
        if session.pending and not self._current(session.pending_snapshot):
            return Plan("reply", "La configurazione è cambiata. Puoi ripetere il comando completo?",
                        issues=["configuration-changed"])
        if session.pending and session.pending_rooms and _short_answer(text):
            choice = session.pending_rooms
            match = choice.select(text)
            if not match:
                return self._ask_room(choice, session.pending)
            catalog = self._catalog()
            if room_choice(catalog, session.pending, language, self.light_path) != choice:
                return _clarification_conflict()
            return self._validate(catalog, match.text, [match.proposal], satellite, language, (), match)
        effective = text
        references = ()
        repeated_light = session.pending_light and light_repetition(session.pending, text)
        answering = bool(session.pending and (
            repeated_light or _clarification_answer(text, self.state, pending_light=session.pending_light) or
            (_restates_action(session.pending, text) and clarification_slots(self.state, text))))
        if answering:
            if not compatible_correction(self.state, session.pending, text):
                return _clarification_conflict()
            pending = session.pending
            if session.pending_light and not repeated_light and _short_answer(text):
                question = self.light_path.clarification(self._catalog(), pending, language)
                if question:
                    return Plan("clarify", question, issues=["missing-light-name"],
                                pending_text=pending, source="light-clarification")
            if resolve_mentions(self.state, text)[0]:
                pending = repair_clarification_base(self.state, pending) or pending
            effective = repeated_light or corrected_command(self.state, pending, text)
            if "termosifone" in words(text) and "termosifone" not in words(effective):
                return _clarification_conflict()
            if batch.split(effective, language) is not None:
                return _clarification_conflict()
        elif _REFERENCE.search(text):
            references = session.last_targets()
            labels = _labels(session, self.state)
            if len(references) != 1 or len(labels) != 1:
                return Plan("clarify", "A quale dispositivo ti riferisci?", issues=["missing-reference"],
                            pending_text=clarification_base(text) if not references and is_light_reference(text) else None)
            effective = text + " (" + labels[0] + ")"
        question = _temperature_question(self.state, effective, language)
        if question:
            return question
        # Include bounded history for the model. The current utterance remains
        # separate so providers can retain their existing prompt format.
        history = [{"user": t.corrected_user or t.user, "original_user": t.user if t.corrected_user else None, "assistant": t.assistant, "kind": t.kind,
                    "targets": t.targets, "actions": t.actions, "command": t.command} for t in session.history
                   if t.kind not in ("abandoned", "cancelled", "ignored", "value-confirmation")]
        if answering and has_climate_qualifier(effective):
            # The reconstructed command already contains the resolved pending
            # intent. Do not feed superseded transcription errors back to the
            # tool model, but retain them in the session transcript.
            while history and history[-1]["kind"] == "clarify":
                history.pop()
        chat = getattr(self.state, "chat_router", None)
        previous_chat = bool(session.history and session.history[-1].kind == "chat"
                             and not session.pending)
        if (chat and route_request(effective, previous_chat=previous_chat) == "chat"
                and not resolve_mentions(self.state, routing_alias_text(effective))[0]):
            history = conversation_history(session.history, getattr(chat, "share_home", False) is True)
            try:
                response = await chat_reply(chat, chat_text(effective), history)
                return Plan("reply", redact_content(response), source="chat")
            except (ProviderError, OSError, ValueError):
                return Plan("error", "Il servizio conversazionale non è disponibile.", issues=["chat-unavailable"])
        if getattr(getattr(self.state, "provider_config", None), "deepseek_home_context", False):
            # A DeepSeek reply may contain a private summary. Do not copy it to
            # an unrelated remote tool provider.
            if self.state.provider_config.tools.kind in ("api", "chatgpt"):
                history = [t for t in history if t["kind"] != "chat"]
        recognizer = self.state.recognizer
        catalog = self._catalog()
        tools = catalog.tools
        rebuilding = getattr(self.state, "model_rebuilding", None)
        if rebuilding and rebuilding.is_set():
            return Plan("error", "Il modello è in aggiornamento.", issues=["model-rebuilding"])
        config = getattr(self.state, "provider_config", None)
        match = None
        if (italian and config and config.tools.kind == "gemma" and not answering
                and uses_individual_light_routes(catalog) and _LIGHT_NEEDS_ROOM.fullmatch(text)):
            return Plan("clarify", "In quale stanza?", issues=["missing-target"],
                        source="room-light", pending_text=text)
        if italian and heating.CONTROL in catalog.tools and heating.radiator_only(effective):
            match = heating.satellite_heating_match(catalog, effective, language, satellite)
            if not match:
                return Plan("clarify", "In quale stanza vuoi controllare il riscaldamento?",
                            issues=["missing-target"], pending_text=effective)
        if not match and answering and heating.control_request(effective):
            match = heating.heating_match(catalog, effective, language)
        # A partial answer must be interpreted together with the original turn.
        # A specific lamp can differ from the room default. Both are verified
        # bindings even when the remaining commands go to a tool provider.
        light_text = repeated_light or text
        full_grammar = not config or config.tools.kind == "gemma" or heating.control_request(effective)
        if not match and (not answering or repeated_light) and (
                full_grammar or (italian and re.match(r"\s*(?:accendi|spegni)\s", light_text, re.I))):
            with measure("hassil", "hassil"):
                if full_grammar:
                    match = heating.heating_match(catalog, text, language)
                if not match:
                    match = self.light_path.recognize(catalog, light_text, language,
                                                      last_targets=references, bindings_only=not full_grammar,
                                                      allow_fan=bool(config and config.tools.kind == "chatgpt"))
                if not match and full_grammar and config and not answering:
                    question = self.light_path.clarification(catalog, text, language)
                    if question:
                        return Plan("clarify", question, issues=["unrecognized-words:alluce"],
                                    pending_text=text, source="light-clarification")
        if (not match and not references and not answering and heating.SETPOINT in tools
                and config and config.tools.kind != "gemma" and italian
                and re.match(r"(?:imposta|porta|metti) (?:il )?(?:termostato|riscaldamento) ", text, re.I)):
            match = recognize_temperature(catalog, text, language)
        if not match and not references and config and config.tools.kind == "gemma":
            reconstructed = answering or bool(
                session.history and session.history[-1].kind == "clarification-answer")
            match = recognize_temperature(catalog, effective, language, reconstructed=reconstructed)
            if not match and not answering and not session.pending:
                question = self._room_question(catalog, effective, language, satellite)
                if question:
                    return question
        if match:
            effective = match.text
            proposed = [match.proposal]
        else:
            if hasattr(recognizer, "get_tool_calls_with_history"):
                future = self.state.llama_executor.submit(
                    recognizer.get_tool_calls_with_history, effective, language, history)
            else:
                future = self.state.llama_executor.submit(recognizer.get_tool_calls, effective, language)
            if rebuilding and rebuilding.is_set():
                future.cancel()
                return Plan("error", "Il modello è in aggiornamento.", issues=["model-rebuilding"])
            try:
                with measure("tools", config.tools.kind if config else "gemma"):
                    proposed, response = await asyncio.wrap_future(future)
            except Exception:
                return Plan("error", "Non riesco a interpretare la richiesta.", issues=["recognition-error"])
            if isinstance(response, TerminalReply):
                return Plan("reply", redact_content(response), source="provider")
            response = redact_content(response)
            if any(name == light_levels.SCRIPT for name, _ in proposed):
                return Plan("clarify", "Which dimmable light and percentage?" if english else
                            "Indica una luce e una percentuale.", issues=["invalid-light-level"])
            if any(name in (studio_white.SCRIPT, studio_palette.SCRIPT, studio_combo.SCRIPT)
                   for name, _ in proposed):
                return Plan("clarify", "Which light and color?" if english else
                            "Per quale luce e quale colore?", issues=["invalid-studio-color"])
        if self.state.tools is not tools or (rebuilding and rebuilding.is_set()):
            return Plan("error", "La configurazione è cambiata. Riprova.",
                        issues=["configuration-changed"])
        if not proposed:
            if references:
                return Plan("clarify", "Puoi ripetere il comando completo?", issues=["missing-reference"])
            if answering:
                return Plan("clarify", "Puoi ripetere il comando completo?",
                            issues=["unresolved-clarification"],
                            pending_text=effective)
            base = clarification_base(effective)
            if base:
                return Plan("clarify", "Which device do you want to control?" if english else
                            "Quale dispositivo vuoi controllare?",
                            issues=["no-tool-match"], pending_text=effective)
            return Plan("reply", response or "Non ho capito.")
        plan = self._validate(catalog, effective, proposed, satellite, language, references, match)
        if references and plan.kind == "action":
            # Pronoun resolution can pick a short internal label. Only describe
            # the action with the name already used for this target in the chat.
            previous = next((t.command for t in reversed(session.history)
                             if t.targets == references and t.kind in ("accepted", "action")), "")
            plan._command = spoken_command(catalog, effective, plan.calls, labels_from=previous)
        return plan

    def _room_question(self, catalog, text, language, satellite):
        choice = room_choice(catalog, text, language, self.light_path)
        if choice and all(self._validate(catalog, m.text, [m.proposal], satellite,
                                        language, (), m).kind == "action" for m in choice.matches):
            return self._ask_room(choice, text)
        return None

    @staticmethod
    def _ask_room(choice, text):
        return Plan("clarify", choice.question(), issues=["ambiguous-target"], pending_text=text,
                    source="area-choice", rooms=choice)

    @staticmethod
    def _validate(catalog, effective, proposed, satellite, language, references, match, *, interpreted_hs=None):
        tools = catalog.tools
        with measure("validation"):
            calls, issues = validate_proposals(catalog, effective, proposed, satellite,
                                               interpreted_hs=interpreted_hs)
        if issues or not calls:
            english = speech_language(language) == "en"
            if "negated-or-conditional" in issues:
                return Plan("reply", "No action taken." if english else
                            "Puoi formulare un comando esplicito?", issues=issues)
            if references:
                return Plan("clarify", "Could you repeat the full command?" if english else
                            "Puoi ripetere il comando completo?", issues=issues)
            question = ("Could you specify the device or action?" if english else
                        "Puoi precisare il dispositivo o il comando?")
            if "missing-target" in issues:
                question = ("Which room or device did you mean?" if english else
                            "A quale stanza o dispositivo ti riferisci?")
            elif "target-granularity" in issues:
                question = ("Which device in the room did you mean?" if english else
                            "Quale dispositivo della stanza intendi?")
            return Plan("clarify", question, calls, issues,
                        pending_text=effective if clarification_base(effective) else None)
        targets = []
        for call in calls:
            for field_name in tools[call.tool_id].name_map:
                value = call.variables.get(field_name)
                if isinstance(value, str):
                    targets.append(value)
                elif isinstance(value, list):
                    targets.extend(v for v in value if isinstance(v, str))
        resolved = tuple(dict.fromkeys(targets))
        if len(calls) > 1 or len(resolved) > 1:
            return Plan("clarify", "Ripeti ogni comando con il suo dispositivo, uno alla volta.",
                        issues=["unreviewed-actions"])
        # Neither an ambiguous label nor a satellite location may redirect
        # a pronoun to another device, even when the proposal came from a model.
        expected = references or ((match.target,) if match else ())
        if expected and (len(calls) != 1 or resolved != expected):
            return Plan("clarify", "A quale dispositivo ti riferisci?", issues=["target-mismatch"])
        temperature = temperature_command(catalog, effective, proposed, calls, resolved)
        command = spoken_command(catalog, effective, calls)
        if satellite:
            for call in calls:
                call.variables["satellite"] = satellite.as_script_variable(language)
        _, direct = direct_light_request(catalog, effective)
        return Plan("action", "", calls, targets=resolved, temperature=temperature,
                    command=command, direct_light=direct)

    async def _same_single_light(self, route):
        """An area action must still reach only the lamp identified at planning."""
        try:
            info = await asyncio.wait_for(self.state.hass.get_home_info(), timeout=4)
            catalog = self._catalog()
            catalog.hass_info = info
            catalog.geometry = HomeGeometry.from_info(info)
            verb = "accendi" if route.level == 100 else "spegni"
            _, current = direct_light_request(catalog, f"{verb} {route.shortcut or route.label}")
            return current == route
        except Exception as error:
            raise ServiceDispatchError("service-not-sent") from error

    def _dictionary_turn(self, session, text, language, satellite, scope):
        config = getattr(self.state, "provider_config", None)
        if not config or config.tools.kind != "gemma":
            return None
        previous = session.history[-1] if session.history and session.last_scope == scope else None
        catalog = self._catalog()
        if session.suggestion:
            if session.suggestion.match is None:
                if not previous or not _short_answer(text):
                    return None
                question = off_question(catalog, self.light_path, text, language, satellite)
                if not question:
                    return None
                return Plan("clarify", question.question, source="dictionary",
                            pending_text="[Audio poco chiaro]", issues=["stt-disagreement"],
                            suggestion=question)
            if uncertain_pronoun(catalog, text, language):
                return Plan("clarify", "Ripeti il comando con il nome della luce.",
                            source="dictionary", issues=["missing-reference"])
            if not _CONFIRM.fullmatch(text.strip()):
                return None
            match = session.suggestion.match
            current = (heating.heating_match(catalog, match.text, language)
                       if match.proposal[0] == heating.CONTROL else
                       self.light_path.recognize(catalog, match.text, language))
            if not previous or current != match:
                return _clarification_conflict()
            return self._validate(catalog, match.text, [match.proposal], satellite, language, (), match)
        if session.pending:
            return None
        suggestion = (suggest_heating(catalog, text, language)
                      or suggest_light(catalog, self.light_path, text, language, previous))
        if not suggestion:
            if uncertain_pronoun(catalog, text, language):
                return Plan("clarify", "Ripeti il comando con il nome della luce.",
                            source="dictionary", issues=["missing-reference"])
            return None
        match = suggestion.match
        check = self._validate(catalog, match.text, [match.proposal], satellite, language, (), match)
        if check.kind != "action":
            return None
        return Plan("clarify", suggestion.question, source="dictionary", pending_text=text,
                    issues=["unrecognized-words"], suggestion=suggestion)

    def _area_turn(self, session, previous, text, language, satellite, scope):
        config = getattr(self.state, "provider_config", None)
        if (not config or config.tools.kind != "gemma" or session.pending
                or uncertain_command(text)
                or (language or "").lower().replace("_", "-").split("-")[0] != "it"):
            return None
        catalog = self._catalog()
        if previous and session.last_scope != scope:
            previous = None
        amount = explicit_degrees(text) if previous else None
        yes = previous and previous.match and _CONFIRM.fullmatch(text.strip())
        if amount or yes:
            command = previous.match.text if yes else f"imposta {previous.room} a {amount}"
            match = recognize_temperature(catalog, command, language)
            if (not match or match.target != previous.target or
                    (previous.match and match.proposal != previous.match.proposal)):
                return _clarification_conflict()
            return self._validate(catalog, match.text, [match.proposal], satellite, language, (), match)
        if (_NEW_REQUEST.search(text) or _REFERENCE.search(text)
                or _CANCEL.fullmatch(text.strip()) or is_cancel(text, language)):
            return None
        prompt = area_fragment(catalog, text, language, reminder=previous is not None)
        if not prompt or (session.require_full_command and not prompt.match):
            return None
        if previous:
            if previous.target != prompt.target:
                return _clarification_conflict()
            if not prompt.match:
                prompt = previous
        match = prompt.match
        if not match:
            return Plan("clarify", f"Quale azione vuoi fare per {prompt.room}?",
                        issues=["missing-action"], area_prompt=prompt)
        check = self._validate(catalog, match.text, [match.proposal], satellite, language, (), match)
        if check.kind != "action" or not check._temperature:
            return _clarification_conflict()
        command = check._temperature
        degrees = str(command.variables[command.field]).replace(".", ",")
        verb = "Confermi" if previous else "Vuoi impostare"
        return Plan("clarify", f"{verb} {degrees} gradi per {prompt.room}?",
                    issues=["missing-action"], area_prompt=prompt)

    def _plan_temperature(self, session, context, text, dry_run, satellite):
        text = text.strip()
        confirming = bool(_CONFIRM.fullmatch(text))
        revision = temperature_revision(text)
        connected = bool(revision and revision["link"])
        question = bool(revision and revision["ending"] not in ("", ".", "!"))
        if session.pending and not (connected or question):
            return None
        if not context and session.history and session.history[-1].kind == "chat":
            return None
        if not confirming and revision is None and not (context and starts_with_value(text)):
            return None
        if confirming and not context:
            return Plan("reply", "Non c'è una modifica da confermare.",
                        issues=["no-pending-confirmation"])
        if revision is None and not confirming:
            return Plan("reply", "Indica il comando completo con stanza e temperatura.",
                        issues=["unsupported-value"])
        if (not context or context.dry_run != dry_run or context.satellite != satellite
                or session.pending or context.confirming != confirming):
            return Plan("reply", "Indica il comando completo con stanza e temperatura.",
                        issues=["missing-reference"])
        if not self._current(context.snapshot):
            return Plan("reply", "La configurazione è cambiata. Puoi ripetere il comando completo?",
                        issues=["configuration-changed"])
        command = context.command if confirming else context.command.revised(revision)
        call = command.validate(self._catalog()) if command else None
        if not self._current(context.snapshot):
            return Plan("reply", "La configurazione è cambiata. Puoi ripetere il comando completo?",
                        issues=["configuration-changed"])
        if not call:
            return Plan("reply", "Non posso applicare questo valore. Indica il comando completo.",
                        issues=["invalid-value-revision"])
        if revision and (not connected or question):
            degrees = str(call.variables[command.field]).replace(".", ",")
            return Plan("clarify", f"Confermi {degrees} gradi per {command.label}?",
                        issues=["confirm-value-revision"], temperature=command)
        if satellite is not None:
            call.variables["satellite"] = satellite
        return Plan("action", "", [call], targets=(command.target,), temperature=command,
                    command=spoken_command(self._catalog(), command.text, [call]))

    async def _alias_turn(self, session, text, language, conversation_id, turn_id,
                          proof, dry_run, snapshot, previous, flight):
        """Only authenticated, consecutive live turns can change local names."""
        defining = is_alias_request(text)
        clarifying = isinstance(previous, va.PendingDestination)
        affirming = bool(_CONFIRM.fullmatch(text.strip()))
        if not defining and ((not clarifying and not affirming)
                             or _CANCEL.fullmatch(text.strip()) or is_cancel(text, language)):
            return Plan("cancelled", "Non ho salvato il nome.", source="alias")
        scope = (snapshot, dry_run, language, proof.device_id if proof else "",
                 proof.satellite_id if proof else "")
        try:
            if not defining and (not previous or previous.scope != scope):
                raise va.Refused("Ripeti la richiesta nella stessa chat.")
            if not dry_run and (not proof or not await proof.verify(
                    self.state, conversation_id, turn_id, text,
                    "" if defining else previous.turn_id)):
                raise va.Refused("Non ho potuto verificare il ruolo di amministratore. "
                                 "Usa un account amministratore di Home Assistant con il bridge aggiornato.")
            if not self._current(snapshot):
                raise va.Refused("La configurazione è cambiata. Ripeti la richiesta.")
            now = self.store.clock()
            if not defining and now >= previous.expires:
                raise va.Refused("È passato troppo tempo. Ripeti la richiesta.")
            if defining or clarifying:
                if defining:
                    request = va.propose(self.state, text, scope, now + 60, turn_id)
                else:
                    request = va.clarify_destination(self.state, previous, "" if affirming else text,
                                                     now + 60, turn_id)
                if session is not None:
                    session.pending_alias = request
                return Plan("clarify", request.question(), source="alias")
            if dry_run:
                return Plan("reply", "Simulazione conclusa. Nessun nome salvato.", source="alias")
            flight.dispatched = True
            await asyncio.to_thread(va.save, self.state, previous)
            return Plan("reply", f"Ho salvato «{previous.alias}» per «{previous.destination}».",
                        source="alias")
        except va.Refused as exc:
            return Plan("reply", str(exc), source="alias")
        except Exception:
            return Plan("reply", "Non ho potuto salvare il nome. Controlla il pannello alias.",
                        source="alias")

    async def handle(self, conversation_id: str, text: str, language: str,
                     turn_id: Optional[str] = None, satellite=None,
                     dry_run: bool = False, audio_token: Optional[str] = None,
                     expected_action: Optional[list[dict]] = None,
                     expected_revision: Optional[int] = None,
                     alias_turn: Optional[va.AliasTurn] = None, origin=()) -> Plan:
        session = self._session(conversation_id, origin, satellite)
        key = ("id", turn_id) if turn_id else ("text", text, language, dry_run)
        completed = session.completed.get(key)
        if completed:
            expires, result = completed
            if self.store.clock() < expires:
                return result
            del session.completed[key]
        flight = session.in_flight.get(key)
        if flight is None:
            flight = Flight()
            flight.task = asyncio.create_task(trace_turn(
                self.state, "tester" if dry_run else "live", lambda: self._handle_locked(
                    session, text, language, turn_id, satellite, dry_run, flight, conversation_id,
                    audio_token, expected_action, expected_revision, alias_turn, origin)))
            session.in_flight[key] = flight

            def finish(done):
                if session.in_flight.get(key) is flight:
                    session.in_flight.pop(key, None)
                if done.cancelled():
                    return
                error = done.exception()
                if error is None:
                    result = done.result()
                    # Without a turn ID, briefly suppress a disconnected
                    # request. Unknown outcomes get a longer safety window.
                    unknown = any(r.get("status") == "unknown" for r in result.results)
                    if turn_id or flight.abandoned or unknown:
                        lifetime = (self.store.ttl if turn_id else
                                    min(self.store.ttl, 60 if unknown else 5))
                        session.completed[key] = (self.store.clock() + lifetime, result)
                        while len(session.completed) > 32:
                            session.completed.popitem(last=False)

            flight.task.add_done_callback(finish)
        flight.waiters += 1
        cancelled = False
        try:
            return await asyncio.shield(flight.task)
        except asyncio.CancelledError:
            cancelled = True
            raise
        finally:
            flight.waiters -= 1
            if cancelled and flight.waiters == 0:
                if flight.dispatched:
                    # An accepted or unknown call must finish and be cached.
                    flight.abandoned = True
                    if flight.task.done():
                        finish(flight.task)
                else:
                    flight.task.cancel()

    async def _profile_turn(self, session, text, lang, snapshot, dry_run, flight=None, listing=None,
                            *, allow_catalog=True):
        import profile_commands
        profile = self.state.home_profile
        if lang not in ("it", "en") or not profile["active"] or not self._current(snapshot):
            return Plan("error", "Configuration changed.", source="profile")
        # Stateless plan() calls must not consume a live or voice-preview prompt.
        interactive = not dry_run or flight is not None
        prompt = session.profile_prompt
        if interactive:
            session.profile_prompt = None
        if (interactive and prompt and prompt[0] == (snapshot, dry_run)
                and prompt[1] == lang and self.store.clock() < prompt[2]):
            from profile_audio import room_answer
            text = room_answer(profile["items"], lang, prompt[4], text)
        missing = profile_commands.missing_room(text, lang)
        if missing:
            if interactive:
                session.profile_prompt = ((snapshot, dry_run), lang, self.store.clock() + 60, *missing)
            return Plan("clarify", "Which room?" if lang == "en" else "In quale stanza?", source="profile")
        extra = recognize_home_extra(text, lang)
        if extra and extra.kind in ("clock", "date", "date_time", "weekday"):
            return await self._home_extra(extra, snapshot, dry_run)
        if lang == "en" and re.fullmatch(
                r"(?:what time is it|what's the time|what day is it|what's the date)[?]?", text.strip(), re.I):
            return await self._plan(session, text, lang)
        verified = None
        if (allow_catalog and not prompt and not is_alias_request(text)
                and catalog_planner.eligible(self.state, text, lang, session, extra, listing)):
            if catalog_planner.veto(text):
                return catalog_planner.stopped(lang)
            if (catalog_planner.mode(self.state) != "fallback"
                    or not profile_commands.locally_resolved(profile, text, lang, listing)):
                verified = await catalog_planner.propose(self, session, text, lang, snapshot, direct=True)
                if isinstance(verified, Plan):
                    return verified
        if dry_run:
            return await profile_commands.run(self, profile, text, lang, snapshot, True, verified=verified)
        async with self.dispatch_lock:
            plan = await profile_commands.run(self, profile, text, lang, snapshot, False, flight, session, listing,
                                              verified=verified)
        chat = getattr(self.state, "chat_router", None)
        if (verified is None and plan.kind == "clarify" and chat and route_request(text) == "chat"
                and not is_alias_request(text) and self._current(snapshot)
                and not any(re.search(r"\b" + re.escape(name) + r"\b", text.casefold())
                            for row in profile["items"] for name in row["names"])):
            try:
                history = conversation_history(session.history, getattr(chat, "share_home", False) is True)
                response = await chat_reply(chat, chat_text(text), history)
                plan = Plan("reply", redact_content(response), source="chat")
            except (ProviderError, OSError, ValueError):
                plan = Plan("reply", "Chat unavailable." if lang == "en" else "Chat non disponibile.")
        command = plan._command if catalog_planner.mode(self.state) != "standard" else ""
        session.record(text, plan.text, "chat" if plan.source == "chat" else plan.kind, plan.targets,
                       command=command, outcome="accepted" if command and plan.results else "")
        return plan

    async def _profile_voice(self, session, text, lang, snapshot, dry_run, flight, listing,
                             heat_question, record, conversation_id, turn_id, runtime,
                             expected_action, expected_revision):
        import profile_audio
        import profile_commands

        previous, pending = session.pending_audio, session.profile_audio
        session.abandon_pending()
        vault = runtime.vault if runtime else None
        doubt = record.disagreement if record else None
        scope = (snapshot, lang, dry_run)
        rows = self.state.home_profile["items"]

        def conflict():
            session.profile_prompt = None
            return Plan("clarify", "Please repeat the full command with the room." if lang == "en" else
                        "Puoi ripetere il comando completo indicando la stanza?",
                        source="profile", issues=["profile-conflict"])

        def cancellation(readings):
            # A cancellation can resemble a clipped name (e.g. "cancel" / "cancello").
            if any(_CANCEL.fullmatch(profile_commands.clean(t)) or is_cancel(t, lang) for t in readings):
                session.profile_prompt = None
                return Plan("cancelled", "Okay, cancelled." if lang == "en" else "Va bene, annullato.",
                            source="profile")

        try:
            if (expected_action is not None or expected_revision is not None and expected_revision != snapshot[2]
                    or record and (record.vosk_conflict or record.vosk_text and text != record.vosk_text)
                    or record and record.revision != snapshot[2]):
                return conflict()
            if cancelled := cancellation(doubt.readings if doubt else (text,)):
                return cancelled
            if lang == "it" and self._current(snapshot):
                from profile_commands import radiator_question
                if heat_question and not doubt and _CONFIRM.fullmatch(text.strip()):
                    question_scope, expires, hint = heat_question
                    if (question_scope != (snapshot, dry_run) or self.store.clock() >= expires
                            or radiator_question(rows, hint[0]) != hint):
                        return _clarification_conflict()
                    text = hint[1]
                elif not heat_question and not session.profile_prompt:
                    heard = text
                    if doubt:
                        readings = [r for r in doubt.readings if r]
                        heard = readings[0] if len(readings) == 1 else ""
                    hint = radiator_question(rows, heard)
                    if hint:
                        session.profile_heat_question = ((snapshot, dry_run), self.store.clock() + 60, hint)
                        return Plan("clarify", f"Vuoi spegnere il riscaldamento in {hint[3]}?",
                                    source="profile", issues=["stt-disagreement"])

            if pending:
                old_scope, expires, request = pending
                if (old_scope != scope or self.store.clock() >= expires or
                        not vault or not vault.get(conversation_id, previous)):
                    pending = None
                elif request.target and not doubt and profile_audio.conflicting_repeat(rows, text, lang, request):
                    return conflict()

            # Try the regular local route first, including an exact answer to "Which room?".
            last_turn = session.history[-1] if session.history else None
            plan = conflict() if doubt else await self._profile_turn(
                session, text, lang, snapshot, dry_run, flight, listing,
                allow_catalog=not (pending or heat_question or record and record.vosk_text))
            if (plan.kind != "clarify" or flight.dispatched or flight.abandoned or not record
                    or not record.audio or record.vosk_text or heat_question or listing
                    or not runtime.config.fallback or not self._current(snapshot)):
                return plan

            if pending is None:
                request = profile_audio.evidence(rows, text, lang, doubt)
                # A known name can fail because a device is offline. Re-transcription
                # cannot fix availability, permissions or a changed registry.
                if request and (doubt or not request.exact_target(rows)):
                    session.pending_audio = turn_id
                    session.profile_audio = (scope, self.store.clock() + 60, request)
                return plan

            if self.store.clock() >= expires or not vault.get(conversation_id, previous):
                return plan
            local = profile_audio.evidence(rows, text, lang, doubt, request)
            if not local or not local.target:
                return plan
            # An exact answer to "Which room?" or a full repetition already had a
            # local route. A bare name after a clipped command still needs both turns.
            if (not doubt and local.exact_target(rows)
                    and (not request.target or profile_audio.evidence(rows, text, lang, None))):
                return plan

            # Never feed a second transcript to chat, an alias editor or a free-form tool.
            session.profile_prompt = None
            turns = [previous, turn_id]
            try:
                stt = await _transcribe_pair(runtime, conversation_id, turns, lang)
                if cancelled := cancellation(stt["corrected"]):
                    return cancelled
                command = profile_audio.verified_command(rows, lang, local, stt["corrected"])
            except (SttError, profile_commands.Unclear):
                return conflict()
            if (not self._current(snapshot) or self.state.stt_runtime is not runtime or
                    flight.abandoned or self.store.clock() >= expires):
                return conflict()
            if session.history and session.history[-1] is not last_turn and session.history[-1].kind == "clarify":
                session.history.pop()
            result = await self._profile_turn(session, command, lang, snapshot, dry_run, flight, allow_catalog=False)
            result.stt = stt
            return result
        finally:
            if vault:
                vault.discard(conversation_id, previous,
                              turn_id if record and session.pending_audio != turn_id else None)

    async def _handle_locked(self, session, text, language, turn_id, satellite, dry_run, flight,
                             conversation_id, audio_token, expected_action, expected_revision, alias_turn,
                             origin):
        async with session.lock:
            heat_question, session.profile_heat_question = session.profile_heat_question, None
            listing, session.listing = session.listing, None
            temperature_context = session.temperature
            session.temperature = None
            area_prompt = session.area_prompt
            session.area_prompt = None
            if session.history and session.history[-1].kind == "value-confirmation":
                session.history[-1].kind = "abandoned"
            runtime = getattr(self.state, "stt_runtime", None)
            vault = runtime.vault if runtime else None
            bound = bool(vault and turn_id and audio_token and
                         vault.bind(conversation_id, turn_id, audio_token))
            snapshot = self._snapshot()
            record = vault.get(conversation_id, turn_id) if bound else None
            lang = speech_language(language)
            if record and record.language and record.language != lang:
                session.profile_prompt = None
                vault.discard(conversation_id, session.pending_audio, turn_id)
                session.abandon_pending()
                return Plan("clarify", "Please repeat the command." if lang == "en" else
                            "Puoi ripetere il comando?", issues=["language-changed"])
            doubt = record.disagreement if record else None
            # A lost or expired audio reference must never turn into a fresh text
            # command. The catalog could have changed since transcription.
            check_revision = getattr(runtime, "accelerator", None) or (record and record.revision is not None)
            if audio_token and (not record or not self._current(snapshot) or
                                (check_revision and record.revision != snapshot[2])):
                session.profile_prompt = None
                if vault:
                    vault.discard(conversation_id, session.pending_audio, turn_id if bound else None)
                session.abandon_pending()
                if not record:
                    return Plan("clarify", "Can you repeat the full command?" if lang == "en"
                                else "Puoi ripetere il comando completo?", issues=["missing-audio-reference"])
                return Plan("reply", "The configuration changed. Can you repeat the command?" if lang == "en"
                            else "Puoi ripetere il comando con la configurazione attuale?",
                            issues=["configuration-changed"])
            if getattr(self.state, "home_profile", {}).get("active"):
                return await self._profile_voice(
                    session, text, lang, snapshot, dry_run, flight, listing, heat_question, record,
                    conversation_id, turn_id, runtime, expected_action, expected_revision)
            if session.profile_audio:
                if vault:
                    vault.discard(conversation_id, session.pending_audio)
                session.profile_prompt = None
                session.abandon_pending()
            simple = None
            if record and (record.vosk_conflict or record.vosk_text):
                # Bind the short command to its original text, configuration and
                # single deterministic route. No generative or contextual retargeting.
                if (not record.vosk_conflict and text == record.vosk_text
                        and not session.pending_alias and not is_alias_request(text)):
                    catalog = self._catalog()
                    if lang == "en":
                        _, simple = english_commands.resolve(catalog, self.light_path, text)
                    else:
                        simple = (heating.heating_match(catalog, text, language)
                                  or self.light_path.recognize(catalog, text, language))
                if not simple or (simple.proposal[0] != heating.CONTROL
                                  and not simple.target.startswith("light.")):
                    vault.discard(conversation_id, session.pending_audio, turn_id)
                    session.abandon_pending()
                    return Plan("clarify", "Please repeat the full command." if lang == "en" else
                                "Non ho capito bene. Puoi ripetere il comando completo?",
                                issues=["stt-disagreement"], source="vosk")
            if doubt and session.pending_alias:
                vault.discard(conversation_id, session.pending_audio, turn_id)
                session.abandon_pending()
                return Plan("reply", "I missed your answer. The name was not saved." if lang == "en" else
                            "Non ho capito la risposta. Nessun nome salvato.",
                            issues=["stt-disagreement"])
            if not doubt and (session.pending_alias or is_alias_request(text)):
                previous = session.pending_alias
                interrupting = _interrupts_alias(text, self.state, previous)
                if vault:
                    vault.discard(conversation_id, session.pending_audio,
                                  turn_id if bound and not interrupting else None)
                session.abandon_pending()
                session.record("", "", "ignored")
                if not interrupting:
                    return await self._alias_turn(session, text, language, conversation_id, turn_id,
                                                  alias_turn, dry_run, snapshot, previous, flight)
            if session.pending and not self._current(session.pending_snapshot):
                if vault:
                    vault.discard(conversation_id, session.pending_audio)
                session.abandon_pending()
            previous_audio = session.pending_audio
            satellite_variable = satellite.as_script_variable(language) if satellite else None
            scope = (snapshot, dry_run, copy.deepcopy(satellite_variable))
            # A clarification must not turn a simulation into a live request,
            # even if a client reuses a conversation ID across microphones.
            if session.pending and session.last_scope != scope:
                if vault:
                    vault.discard(conversation_id, previous_audio, turn_id if bound else None)
                session.abandon_pending()
                return _clarification_conflict(language=language)
            suggestion = None
            if (doubt and not session.pending and not session.pending_repeat and not area_prompt
                    and not (temperature_context and temperature_context.confirming)):
                catalog = self._catalog()
                agreed = (agreed_room_light(catalog, self.light_path, doubt.readings, language)
                          or agreed_heating(catalog, doubt.readings, language, satellite))
                if agreed:
                    text = agreed
                    doubt = None
                elif (config := getattr(self.state, "provider_config", None)) and config.tools.kind == "gemma":
                    suggestion = (disputed_heating_suggestion(catalog, doubt.readings, language, satellite)
                                  or disputed_light_question(catalog, self.light_path, doubt.readings,
                                                            language, satellite))
            previous = vault.get(conversation_id, previous_audio) if vault and previous_audio else None
            previous_readings = (previous.disagreement.readings
                                 if previous and previous.disagreement and previous.language == lang else ())
            if (not doubt and previous_readings and _safe_reading(self.state, text, language)
                    and (_restates_action(session.pending, text) or _clarification_answer(text, self.state))
                    and correction_target_conflict(self.state, (*previous_readings, text))):
                vault.discard(conversation_id, previous_audio, turn_id if bound else None)
                session.abandon_pending()
                return _clarification_conflict(language=language, target=True)
            disputed = bool(doubt or session.pending_repeat)
            related_pair = _related_audio(self.state, session, previous, record, text, language)
            related = bool(disputed and previous and record and related_pair)
            compound = None
            extra = None
            if doubt and not related:
                # Never interpret a hypothesis as an action, alias or confirmation.
                was_pending = bool(session.pending or session.pending_repeat or area_prompt or
                                   (temperature_context and temperature_context.confirming))
                if not was_pending:
                    extra = agreed_clock_question(doubt.readings, language)
                if not extra:
                    vault.discard(conversation_id, previous_audio)
                    question = _speech_question(self.state, session, doubt.readings, language,
                                                snapshot, scope, turn_id, was_pending, suggestion,
                                                target_conflict=correction_target_conflict(
                                                    self.state, (*previous_readings, *doubt.readings)))
                    if session.pending_audio != turn_id:
                        vault.discard(conversation_id, turn_id)
                    return question
            elif not doubt:
                raw = text
                text = self._script_request(text, language)
                if text is None:
                    if vault:
                        vault.discard(conversation_id, previous_audio, turn_id if bound else None)
                    session.abandon_pending()
                    return Plan("clarify", "Quale dispositivo intendi?", issues=["ambiguous-target"])
                extra = recognize_home_extra(text, language, self.state)
                if (not simple and not related and not disputed and not area_prompt and not temperature_context
                        and not (record and record.disagreement) and catalog_planner.mode(self.state) != "standard"):
                    try:
                        candidate = await self._catalog_route(session, raw, text, lang, satellite, scope,
                                                              extra, listing)
                    except asyncio.CancelledError:
                        if vault:
                            vault.discard(conversation_id, previous_audio, turn_id if bound else None)
                        session.abandon_pending()
                        raise
                    if isinstance(candidate, Plan):
                        compound, extra = candidate, None
                    elif isinstance(candidate, HomeExtra):
                        extra = candidate
            if extra:
                if vault:
                    vault.discard(conversation_id, previous_audio, turn_id if bound else None)
                session.abandon_pending()
                session.record("", "", "ignored")
                return await self._home_extra(extra, snapshot, dry_run, flight,
                                              expected_action, expected_revision, session, scope)
            if not doubt and compound is None:
                compound = await self._compound(text, language, satellite, scope, listing)
            level_plan = None if compound else self._level_turn(session, text, language, satellite, scope)
            temperature_plan = self._plan_temperature(session, temperature_context, text, dry_run,
                                                      satellite_variable)
            area_plan = self._area_turn(session, area_prompt, text, language, satellite, scope)
            dictionary_plan = self._dictionary_turn(session, text, language, satellite, scope)
            room_plan = None
            if (not doubt and session.pending and not session.pending_rooms and not session.suggestion
                    and not session.pending_repeat and _short_answer(text)):
                match = None
                light = _LIGHT_NEEDS_ROOM.fullmatch(session.pending)
                if light and not uncertain_command(text):
                    catalog = self._catalog()
                    # Preserve the full answer for alias and exposure checks. A room
                    # must resolve to one lamp or the explicitly configured light group.
                    command = light[1] + " " + text.strip()
                    label = re.sub(r"^(?:il|lo|la|in)\s+", "", text.strip().casefold()).rstrip(".!")
                    configured, route = room_lights.match(catalog, command)
                    if configured or label in _MAIN_LIGHTS or label == VARIANT:
                        match = self.light_path.recognize(catalog, command, language)
                        if not match or not match.target.startswith("light.") or (configured and not route):
                            room_plan = _clarification_conflict()
                elif heating.radiator_only(session.pending):
                    # Resolve the full phrase before comparing entity mentions. The word
                    # "riscaldamento" alone can also name the central relay.
                    catalog = self._catalog()
                    room = re.sub(r"^(?:il|lo|la)\s+", "", text.strip(), count=1, flags=re.I)
                    command = session.pending.rstrip(" .!") + " " + room
                    match = heating.heating_match(catalog, command, language)
                    if match and any(ids != {match.target} for _, _, ids in resolve_mentions(catalog, text)[0]):
                        match = None
                elif (explicit_degrees(session.pending)
                      and re.fullmatch(r"(?:(?:il|la) )?(?:salone|camera)[.!]?", text.strip(), re.I)):
                    catalog = self._catalog()
                    match = recognize_temperature(catalog, f"{session.pending} {text.strip()}", language,
                                                  reconstructed=True)
                if match:
                    room_plan = self._validate(catalog, match.text, [match.proposal],
                                               satellite, language, (), match)
            config = getattr(self.state, "provider_config", None)
            acknowledgment = _acknowledgment(text)
            if (session.pending and not temperature_plan and not room_plan and config and config.tools.kind == "gemma"
                    and not acknowledgment and _short_answer(text) and not uncertain_command(text)):
                combined = complete_temperature(session.pending, text)
                if combined:
                    room_plan = self._room_question(self._catalog(), combined, language, satellite)
                    if room_plan and not related_pair:
                        related_pair = _related_audio(
                            self.state, session, previous, record, text, language, room_plan._rooms)
            recognized_answer = bool(session.pending and (
                room_plan or
                (session.pending_rooms and not acknowledgment and _short_answer(text)) or
                (session.pending_light and light_repetition(session.pending, text))
                or _clarification_answer(text, self.state, pending_light=session.pending_light)))
            cancel = bool(_CANCEL.fullmatch(text.strip())) or is_cancel(text, language)
            fallback_enabled = bool(runtime and runtime.config.fallback)
            # A text-only exchange has no recordings to recover. Mixed turns
            # still report unavailable audio instead of sending a partial pair.
            can_correct = (fallback_enabled and related_pair and not compound and not level_plan
                           and bool(previous_audio or audio_token))
            color_request = studio_white.preset(text) is not None or bool(studio_palette.description(text))
            explicit_new = bool(color_request or _NEW_REQUEST.search(text) or _REFERENCE.search(text)
                                or uncertain_command(text) or route_request(text) == "chat")
            continuing = bool(session.pending and not cancel and temperature_plan is None and (
                recognized_answer or can_correct or (
                    _restates_action(session.pending, text) and clarification_slots(self.state, text))))
            if level_plan or color_request or (session.pending_rooms and explicit_new):
                continuing = False
            if session.suggestion:
                continuing = bool(dictionary_plan)
            if disputed:
                continuing = related
            if compound:
                continuing = False
            if session.pending and not continuing:
                if vault:
                    vault.discard(conversation_id, previous_audio)
                previous_audio = None
            if cancel or (session.pending and not continuing):
                session.abandon_pending()
            try:
                if simple:
                    plan = self._validate(self._catalog(), simple.text, [simple.proposal],
                                          satellite, language, (), simple)
                    plan.source = "vosk"
                    if lang == "en":
                        plan.text = ("Preview — " + text + "." if plan.kind == "action"
                                     else "Please repeat the full command.")
                elif compound:
                    plan = compound
                elif related and (doubt or not _restates_action(session.pending, text)):
                    plan = Plan("clarify", issues=["stt-disagreement"])
                elif related:
                    # Process a clear repetition independently before considering the API.
                    standalone = copy.copy(session)
                    standalone.pending = None
                    standalone.pending_repeat = False
                    plan = await self._plan(standalone, text, language, satellite)
                else:
                    plan = level_plan or area_plan or dictionary_plan or temperature_plan or room_plan or await self._plan(
                        session, text, language, satellite)
            except asyncio.CancelledError:
                if vault:
                    vault.discard(conversation_id, previous_audio, turn_id if bound else None)
                session.abandon_pending()
                raise
            if record:
                plan.stt = {"primary": record.provider, "latency_ms": record.latency_ms}
            corrected_current = None
            unresolved = (plan.kind == "clarify" or
                          (plan.kind == "reply" and not plan.source and not plan.issues))
            if unresolved and continuing and can_correct:
                session.fallback_used = True
                try:
                    if not bound or not vault.get(conversation_id, previous_audio):
                        if plan.issues != ["missing-target"] and not plan._rooms:
                            plan = Plan("reply", "I am missing one recording. Can you repeat the full command?"
                                        if lang == "en" else
                                        "Mi manca una delle registrazioni. Puoi ripetere il comando completo?",
                                        issues=["stt-fallback-missing-audio"])
                    else:
                        plan, corrected_current = await self._correct(
                            session, text, language, satellite, runtime, conversation_id,
                            previous_audio, turn_id, room_plan)
                except asyncio.CancelledError:
                    session.abandon_pending()
                    raise
                except SttError:
                    if plan.issues != ["missing-target"] and not plan._rooms:
                        plan = Plan("reply", "A second transcription is unavailable. Can you repeat the full command?"
                                    if lang == "en" else
                                    "La ritrascrizione non è disponibile. Puoi ripetere il comando completo?",
                                    issues=["stt-fallback-unavailable"])
                finally:
                    vault.discard(conversation_id, previous_audio, turn_id if bound else None)
                    session.pending_audio = None
            # A local clarification may keep an older intent while answering
            # an acknowledgment or room fragment. Store audio only when this
            # recording itself contains a command that can open a new pair.
            retain_audio = bool(bound and fallback_enabled and not session.fallback_used and
                                plan.kind == "clarify" and plan.pending_text and not plan._suggestion and
                                _audio_anchor(self.state, text, language) and
                                compatible_correction(self.state, text, plan.pending_text))
            if vault:
                vault.discard(conversation_id, previous_audio)
                if bound and not retain_audio:
                    vault.discard(conversation_id, turn_id)
            if plan.kind == "action" and not dry_run:
                if getattr(plan, "_following_read", None) and (
                        expected_action is not None or expected_revision is not None):
                    return Plan("error", "Il comando risolto è cambiato. Ripeti l'anteprima.",
                                issues=["approved-action-changed"])
                async with self.dispatch_lock:
                    routes = getattr(plan, "_routes", (plan._direct_light,))
                    if plan.source == "batch-run":
                        try:
                            read = getattr(plan, "_following_read", None)
                            if read:
                                check = await execute_home_extra(self.state, read)
                                if check.issue:
                                    raise ServiceDispatchError("target-unavailable")
                            if hasattr(plan, "_inventory"):
                                category, lang, selected = plan._inventory
                                if selected:
                                    fresh = await status_queries.read_status(self.state, category, lang, LED_ENTITY)
                                    if not set(selected).issubset(fresh.items):
                                        raise ServiceDispatchError("target-unavailable")
                            for route in routes:
                                if route and not await self._same_single_light(route):
                                    raise ServiceDispatchError("target-unavailable")
                            if (any(isinstance(c, KitchenLedCall) for c in plan.calls)
                                    and not await home_extra_current_exposure(self.state.hass, LED_ENTITY)):
                                raise ServiceDispatchError("target-unavailable")
                            services = [(call.script_id, script_availability(self.state, call, route),
                                         call.variables) for call, route in zip(plan.calls, routes)]
                            await asyncio.wait_for(self.state.hass.check_services(services), timeout=5)
                        except Exception as error:
                            issue = error.issue if isinstance(error, ServiceDispatchError) else "service-not-sent"
                            plan.kind = "error"
                            plan.issues.append(issue)
                            plan.text = "Nessun comando inviato. " + DISPATCH_MESSAGES[issue]
                    for call, direct in zip(plan.calls, routes, strict=True):
                        if plan.kind == "error":
                            break
                        if flight.abandoned:
                            plan.kind = "error"
                            plan.text = "Richiesta interrotta. Verifica gli esiti disponibili."
                            plan.issues.append("client-disconnected")
                            break
                        if direct:
                            try:
                                same_light = await self._same_single_light(direct)
                            except ServiceDispatchError as error:
                                _record_dispatch_failure(plan, call, error.issue)
                                break
                            if not same_light:
                                session.abandon_pending()
                                if plan.results:
                                    _record_dispatch_failure(plan, call, "target-unavailable")
                                    break
                                return Plan("reply", "Non posso verificare che la luce sia ancora l'unica "
                                            "nella stanza. Non ho eseguito il comando.",
                                            issues=["configuration-changed"])
                        # Hold the configuration lease through HA acceptance.
                        # A web edit cannot begin while this call is in progress.
                        lock = self.state.configuration_lock
                        if not lock.acquire(blocking=False):
                            plan.kind = "error"
                            plan.text = "La configurazione sta cambiando. Riprova."
                            plan.issues.append("configuration-changed")
                            break
                        try:
                            if (not self._current(snapshot) or
                                    (expected_revision is not None and
                                     self.state.configuration_revision != expected_revision)):
                                plan.kind = "error"
                                plan.text = "La configurazione è cambiata. Riprova."
                                plan.issues.append("configuration-changed")
                                break
                            if expected_action is not None and json.dumps([
                                {"script": item.script_id, "variables": item.variables}
                                for item in plan.calls
                            ], sort_keys=True) != json.dumps(expected_action, sort_keys=True):
                                plan.kind = "error"
                                plan.text = "Il comando risolto è cambiato. Ripeti l'anteprima."
                                plan.issues.append("approved-action-changed")
                                break
                            availability = script_availability(self.state, call, direct)
                            flight.dispatched = True
                            with measure("dispatch"):
                                if isinstance(call, KitchenLedCall):
                                    request = HomeExtra("led", LED_ENTITY, call.variables["action"])
                                    receipt = await execute_home_extra(
                                        self.state, request, can_send=lambda: not flight.abandoned)
                                    if receipt.issue:
                                        raise ServiceDispatchError(receipt.issue)
                                else:
                                    receipt = await self.state.hass.call_service(
                                        "script", "turn_on", service_data={"variables": call.variables},
                                        target={"entity_id": call.script_id}, availability=availability,
                                        timeout=10, can_send=lambda: not flight.abandoned)
                            plan.results.append({"script": call.script_id, "status": "accepted"})
                            if (isinstance(receipt, ServiceReceipt) and receipt.partial_availability
                                    and "partial-availability" not in plan.issues):
                                plan.issues.append("partial-availability")
                        except ServiceDispatchError as error:
                            _record_dispatch_failure(plan, call, error.issue)
                            break
                        except Exception:
                            _record_dispatch_failure(plan, call, "service-error" if flight.dispatched
                                                     else "service-not-sent")
                            break
                        finally:
                            lock.release()
                    else:
                        plan.kind = "accepted"
                        plan.text = ("Got it." if (language or "").lower().startswith("en")
                                     else "Ricevuto.")
                        if (plan.source != "batch-run" and isinstance(receipt, ServiceReceipt)
                                and receipt.heating_enabled is not None):
                            if call.tool_id == heating.SETPOINT:
                                value = str(call.variables["temperatura"]).replace(".", ",")
                                plan.text = f"Obiettivo impostato a {value} gradi."
                                if not receipt.heating_enabled:
                                    plan.text += " Il controllo della stanza è spento."
                            elif call.tool_id == heating.CONTROL:
                                mode = "attivato" if receipt.heating_enabled else "disattivato"
                                plan.text = f"Controllo del riscaldamento {mode}."
                                if lang == "en":
                                    plan.text = ("Heating enabled." if receipt.heating_enabled
                                                 else "Heating disabled.")
                        if "partial-availability" in plan.issues:
                            plan.text += " Alcune luci risultavano non disponibili."
                if plan.source == "batch-run" and plan.results:
                    plan.text = await batch.outcome(self.state.hass, plan, lang)
                    read = getattr(plan, "_following_read", None)
                    if read and plan.kind == "accepted" and not flight.abandoned:
                        plan._action_reply = plan.text
                        if self._current(snapshot):
                            report = await self._home_extra(read, snapshot, False, session=session, scope=scope)
                            plan.text += " " + report.text
                            plan.issues.extend(report.issues)
                            if getattr(report, "_listen_for_followup", False):
                                plan._listen_for_followup = True
                        else:
                            plan.issues.append("configuration-changed")
                            plan.text += " Read unavailable." if lang == "en" else " Lettura non disponibile."
                    if getattr(plan, "_unknown", ()):
                        plan.text += status_queries.warning(plan._unknown, plan._inventory[1])
            session.pending_rooms = None
            session.pending_repeat = False
            session.suggestion = None
            session.last_scope = scope
            if plan._area_prompt and not flight.abandoned and self._current(snapshot):
                session.area_prompt = plan._area_prompt
                session.require_full_command = False
            if plan.kind == "clarify" and plan.pending_text:
                session.pending = plan.pending_text
                session.suggestion = plan._suggestion
                if plan._rooms:
                    session.pending_rooms = plan._rooms
                session.pending_light = plan.source == "light-clarification"
                session.pending_snapshot = snapshot
                session.require_full_command = False
                session.pending_audio = turn_id if retain_audio else None
            else:
                if vault:
                    vault.discard(conversation_id, turn_id if bound else None)
                if plan.kind in ("accepted", "action"):
                    session.pending = None
                    session.pending_light = False
                    session.pending_snapshot = None
                    session.pending_audio = None
                    session.fallback_used = False
                    session.require_full_command = False
                elif session.pending:
                    session.abandon_pending()
            successful = plan.kind in ("accepted", "action")
            value_confirmation = False
            if (plan._temperature and (successful or plan.kind == "clarify")
                    and not flight.abandoned and self._current(snapshot)):
                value_confirmation = plan.kind == "clarify"
                session.temperature = TemperatureContext(
                    copy.deepcopy(plan._temperature), snapshot, dry_run, copy.deepcopy(satellite_variable),
                    confirming=value_confirmation)
            actions = model_actions(plan.calls) if successful else ()
            history_kind = ("ignored" if "no-pending-command" in plan.issues or plan.source == "batch"
                            else "abandoned" if "clarification-conflict" in plan.issues
                            else "value-confirmation" if value_confirmation or plan._area_prompt
                            else "chat" if plan.source == "chat" else plan.kind)
            outcome = ""
            if plan.results or (plan.source == "batch-run" and plan.kind == "error"):
                outcome = next((issue for issue in plan.issues if issue in DISPATCH_MESSAGES), "")
                if plan.kind == "error" and outcome and any(r["status"] == "accepted" for r in plan.results):
                    outcome = "partial-unknown" if outcome == "service-error" else "partial-dispatch"
                elif plan.kind == "accepted" and "partial-availability" in plan.issues:
                    outcome = "partial-availability"
            session.record(text, getattr(plan, "_action_reply", plan.text), history_kind,
                           plan.targets if successful else (), actions,
                           command=plan._command if successful or plan.results or outcome else "", outcome=outcome)
            if corrected_current and session.history:
                session.history[-1].corrected_user = corrected_current
            return plan

    async def _correct(self, session, text, language, satellite, runtime, conversation_id,
                       previous_audio, turn_id, room_plan):
        local_readings = [
            reading for key in (previous_audio, turn_id)
            if (record := runtime.vault.get(conversation_id, key)) and record.disagreement
            for reading in record.disagreement.readings
        ]
        stt = await _transcribe_pair(runtime, conversation_id, [previous_audio, turn_id], language)
        first, answer = stt["corrected"]
        other_readings = (session.pending or "", text, first, answer)
        choice = room_plan._rooms if room_plan else session.pending_rooms
        if correction_target_conflict(self.state, (*local_readings, *other_readings),
                                      room_choice=choice if not local_readings else None):
            return _clarification_conflict(stt, language=language, target=True), None
        # A second transcript cannot choose a new color or brightness.
        if any(recognize_home_extra(t, language) or batch.split(t, language) is not None
               or studio_palette.mentions_color(t)
               or light_levels.reserved(self.state, t)
               for t in (first, answer, *local_readings, session.pending or "", text)):
            return _clarification_conflict(stt, language=language), None
        if session.suggestion:
            # A second recognizer cannot grant consent for a dictionary repair.
            return _clarification_conflict(stt, language=language), None
        if room_plan:
            # The spoken value and room arrived in separate turns. A second
            # reading may reveal a conflict, but cannot select either option.
            if (not _temperature_question(self.state, first, language)
                    or not compatible_correction(self.state, session.pending, first)
                    or not compatible_correction(self.state, session.pending, answer)
                    or _CANCEL.fullmatch(answer.strip()) or _NEW_REQUEST.search(answer)):
                return _clarification_conflict(stt, language=language), None
            room_plan.stt = stt
            return room_plan, answer
        if session.pending_rooms:
            # A second ASR reading can also truncate a room's name. Keep the
            # choice open instead of treating that output as explicit consent.
            choice = session.pending_rooms
            catalog = self._catalog()
            if (uncertain_command(answer) or _CANCEL.fullmatch(answer.strip())
                    or room_choice(catalog, first, language, self.light_path) != choice):
                return _clarification_conflict(stt, language=language), None
            plan = self._ask_room(choice, session.pending)
            plan.stt = stt
            return plan, answer
        if not compatible_correction(self.state, first, answer, guard_prefix=True):
            return _clarification_conflict(stt, language=language), None
        if clarification_slots(self.state, answer) or _clarification_answer(answer, self.state):
            effective = corrected_command(self.state, first, answer)
            if any(not preserves_reading(self.state, effective, reading)
                   for reading in local_readings):
                return _clarification_conflict(stt, language=language), None
            if any(truncated_target_ids(self.state, reading)
                   and not preserves_reading(self.state, effective, reading)
                   for reading in other_readings):
                return _clarification_conflict(stt, language=language, target=True), None
            # A second transcript can supply a missing detail. Any conflict with
            # an already recognized value or target calls for a full restatement.
            if (not compatible_correction(self.state, session.pending, effective, guard_prefix=True) or
                    not compatible_correction(self.state, effective, text, guard_prefix=True)):
                return _clarification_conflict(stt, language=language), None
            mentions, units = clarification_slots(self.state, effective) or ((), {})
            known_mentions, known_units = clarification_slots(self.state, session.pending) or ((), {})
            if ((known_mentions and not mentions) or (known_units and not units) or
                    ((has_target_qualifier(session.pending) or has_target_qualifier(text)) and
                     not has_target_qualifier(effective))):
                return _clarification_conflict(stt, language=language), None
            shadow = copy.copy(session)
            shadow.history = copy.copy(session.history)
            if shadow.history:
                shadow.history[-1] = copy.copy(shadow.history[-1])
                shadow.history[-1].corrected_user = first
            shadow.pending = None
            shadow.history.append(Turn(text, "", "clarification-answer", corrected_user=answer))
            plan = await self._plan(shadow, effective, language, satellite)
            if plan.kind != "clarify" or (plan.pending_text and (mentions or units)):
                if session.history:
                    session.history[-1].corrected_user = first
                plan.stt = stt
                return plan, answer
        return Plan("reply", "The command is still unclear. Can you repeat it with the device or room name?"
                    if speech_language(language) == "en" else
                    "Il comando resta ambiguo. Puoi ripeterlo per intero, indicando il dispositivo o la stanza?",
                    issues=["stt-fallback-unresolved"], stt=stt), None


def live_coordinator(state: Any) -> ConversationCoordinator:
    """Return the shared coordinator for the application's event loop."""
    coordinator = getattr(state, "conversation_coordinator", None)
    if coordinator is None:
        coordinator = ConversationCoordinator(state, SessionStore(
            ttl=getattr(state, "session_ttl", 900),
            max_turns=getattr(state, "session_turns", 12),
        ))
        state.conversation_coordinator = coordinator
    return coordinator

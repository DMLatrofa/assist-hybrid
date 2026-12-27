# Modified for Assist Hybrid. Copyright 2026 Domenico Mattia Latrofa. Apache-2.0.
import asyncio
import logging
import time
from typing import Any, Dict, List, Optional

from wyoming.asr import Transcribe, Transcript
from wyoming.audio import AudioStart, AudioChunk, AudioStop
from stt import AudioFormat, MAX_AUDIO, valid_ref
from wyoming.error import Error
from wyoming.event import Event
from wyoming.handle import Handled, NotHandled
from wyoming.info import Attribution, Describe, HandleModel, HandleProgram, Info
from wyoming.server import AsyncEventHandler

from const import APP_NAME, APP_SLUG, APP_VERSION, AppState
from conversation import ConversationCoordinator, live_coordinator
from hass_api import SatelliteInfo
from tool_mapping import MappedCall
from voice_aliases import AliasTurn
from turn_context import DISPATCH_MESSAGES

_SPOKEN_FAILURES = {**DISPATCH_MESSAGES,
                    "chat-unavailable": "Il servizio conversazionale non è disponibile."}

_LOGGER = logging.getLogger(__name__)

# Satellite context is helpful for disambiguation, but must never hold a voice
# command open indefinitely if Home Assistant's registry API stalls.
SATELLITE_TIMEOUT = 10.0
SERVICE_CALL_TIMEOUT = 10.0
MODEL_REBUILDING_TEXT = (
    "The script agent is loading or rebuilding its model cache. "
    "Please try again shortly."
)


async def _wait_for_service_calls(
    service_calls: List[Any], timeout: float = SERVICE_CALL_TIMEOUT
) -> None:
    """Wait until Home Assistant accepts at least one script call."""
    results = await asyncio.gather(
        *(
            asyncio.wait_for(service_call, timeout=timeout)
            for service_call in service_calls
        ),
        return_exceptions=True,
    )
    errors: List[Exception] = [
        result for result in results if isinstance(result, Exception)
    ]
    if len(errors) == len(results):
        raise errors[0]
    for err in errors:
        if isinstance(err, TimeoutError):
            _LOGGER.error("A script call timed out after %s second(s)", timeout)
        else:
            _LOGGER.error("A script call failed: %s", err)


def _missing_required_error_text(calls: List[MappedCall]) -> str:
    """Describe script calls that are missing required parameters."""
    if len(calls) == 1:
        call = calls[0]
        return (
            f"Cannot run {call.script_id}: missing required parameter(s): "
            f"{', '.join(call.missing_required)}"
        )

    details = "; ".join(
        f"{call.script_id} ({', '.join(call.missing_required)})" for call in calls
    )
    return f"Cannot run scripts because required parameters are missing: {details}"


class ScriptAgentEventHandler(AsyncEventHandler):
    """Event handler for clients."""

    def __init__(
        self,
        state: AppState,
        *args: Any,
        **kwargs: Any,
    ) -> None:
        """Initialize event handler."""
        super().__init__(*args, **kwargs)

        self.client_id = str(time.monotonic_ns())
        self.state = state

        self._info_event: Optional[Event] = None
        self._speech = None
        self._audio = bytearray()

    async def handle_event(self, event: Event) -> bool:
        """Handle Wyoming event."""
        try:
            return await self._handle_event(event)
        except Exception:
            _LOGGER.exception("Error handling event")

        return True

    async def _handle_event(self, event: Event) -> bool:
        """Handle Wyoming event."""
        runtime = getattr(self.state, "stt_runtime", None)
        if event.type == "script-agent-discard":
            data = event.data or {}
            if runtime:
                runtime.vault.discard_unbound(data.get("conversation_id"),
                                              data.get("turn_id"), data.get("audio_token"))
            return False
        if Transcribe.is_type(event.type):
            request = Transcribe.from_event(event)
            context = request.context or {}
            if not (runtime and runtime.config.primary.kind != "none" and
                    context.get("script_agent_audio") == 1 and
                    valid_ref(context.get("turn_id")) and valid_ref(context.get("audio_token"))):
                await self.write_event(Error(text="STT adapter required", code="stt-error").event())
                return False
            self._speech_runtime = runtime
            self._speech_revision = None
            lock = getattr(self.state, "configuration_lock", None)
            if lock is not None:
                if not getattr(runtime, "accelerator", None) and not runtime.config.fallback:
                    # Plain STT needs only the revision. Another room can hold the
                    # lock during dispatch. AudioStop and the coordinator both
                    # reject this turn if a configuration change intervenes.
                    if not self.state.model_rebuilding.is_set():
                        self._speech_revision = self.state.configuration_revision
                elif lock.acquire(blocking=False):
                    try:
                        if not self.state.model_rebuilding.is_set():
                            self._speech_revision = self.state.configuration_revision
                    finally:
                        lock.release()
                if self._speech_revision is None:
                    await self.write_event(Error(text="Configuration busy", code="stt-error").event())
                    return False
            # Opt in at stream start. Switching debug on mid-sentence must never backfill audio.
            self._debug_epoch, self._trial = runtime.audio_debug.stream_mode()
            self._speech = (request, None)
            self._audio.clear()
            return True
        if getattr(self, "_speech", None) is not None:
            request, fmt = self._speech
            if AudioStart.is_type(event.type):
                start = AudioStart.from_event(event)
                fmt = AudioFormat(start.rate, start.width, start.channels)
                if not fmt.valid() or self._audio:
                    self._speech = None
                    self._audio.clear()
                    await self.write_event(Error(text="Invalid audio", code="stt-error").event())
                    return False
                self._speech = (request, fmt)
                return True
            if AudioChunk.is_type(event.type):
                chunk = AudioChunk.from_event(event)
                if (not fmt or AudioFormat(chunk.rate, chunk.width, chunk.channels) != fmt or
                        len(self._audio) + len(chunk.audio) > MAX_AUDIO):
                    self._speech = None
                    self._audio.clear()
                    await self.write_event(Error(text="Invalid audio", code="stt-error").event())
                    return False
                self._audio.extend(chunk.audio)
                return True
            if AudioStop.is_type(event.type):
                self._speech = None
                context = request.context
                audio = bytes(self._audio)
                self._audio.clear()
                try:
                    if (not fmt or runtime is not self._speech_runtime or
                            self._speech_revision is not None and
                            self._speech_revision != self.state.configuration_revision):
                        raise ValueError("Speech configuration changed")
                    if self._trial and runtime.config.primary.kind != "wyoming":
                        raise ValueError("Voice trial requires local STT")
                    result = await runtime.primary(context["turn_id"], context["audio_token"],
                                                   audio, fmt, request.language or "it",
                                                   context.get("conversation_id"),
                                                   revision=self._speech_revision,
                                                   debug_epoch=self._debug_epoch,
                                                   trial=self._trial)
                    # HA must never receive the command, even if the trial ended
                    # or the user cleared the samples while decoding.
                    if self._trial or runtime.audio_debug.stream_mode()[1]:
                        result = ""
                    await self.write_event(Transcript(text=result, language=request.language).event())
                except Exception:
                    await self.write_event(Error(text="STT unavailable", code="stt-error").event())
                    return False
                return True
            self._speech = None
            self._audio.clear()
            return False

        if Describe.is_type(event.type):
            await self._write_info()
            return True

        if Transcript.is_type(event.type):
            transcript = Transcript.from_event(event)

            try:
                if self.state.model_rebuilding.is_set() or (
                    not self.state.recognizer.ready
                ):
                    await self.write_event(
                        Error(
                            text=MODEL_REBUILDING_TEXT,
                            code="model-rebuilding",
                        ).event()
                    )
                    return True

                context = dict(transcript.context or {})
                grant = context.pop("alias_grant", None)
                context.pop("alias_question", None)
                response_context = context if transcript.context is not None else None
                conversation_id = context.get("conversation_id")
                has_session = isinstance(conversation_id, str) and bool(conversation_id)
                satellite = None
                device_id = context.get("device_id")
                satellite_id = context.get("satellite_id")
                if device_id or satellite_id:
                    try:
                        satellite = await asyncio.wait_for(
                            self.state.hass.get_satellite_info(device_id, satellite_id),
                            timeout=SATELLITE_TIMEOUT,
                        )
                    except Exception:
                        _LOGGER.warning("Could not resolve satellite context")

                # Clients without a conversation ID receive a fresh, isolated
                # coordinator for this request only.
                coordinator = (live_coordinator(self.state) if has_session
                               else ConversationCoordinator(self.state))
                intent_started = time.monotonic()
                plan = await coordinator.handle(
                    conversation_id if has_session else "anonymous",
                    transcript.text, transcript.language or "en",
                    turn_id=(context["turn_id"] if has_session and
                             isinstance(context.get("turn_id"), str) else None),
                    satellite=satellite,
                    origin=(device_id or "", satellite_id or ""),
                    alias_turn=(AliasTurn(grant, device_id or "", satellite_id or "")
                                if has_session and grant else None),
                    audio_token=(context.get("audio_token") if has_session and
                                 context.get("script_agent_audio") == 1 else None),
                )
                if runtime and has_session and context.get("script_agent_audio") == 1:
                    elapsed = round((time.monotonic() - intent_started) * 1000)
                    runtime.audio_debug.finish(conversation_id, context.get("turn_id"), plan, elapsed)
                missing = [call for call in plan.calls if call.missing_required]
                if plan.source == "alias" and plan.kind == "clarify":
                    context["alias_question"] = True
                if not has_session and missing:
                    await self.write_event(Error(
                        text=_missing_required_error_text(missing),
                        code="missing-required-parameters",
                    ).event())
                elif plan.kind == "error" and plan.source in ("batch-run", "home-extra", "profile"):
                    await self.write_event(Handled(text=plan.text, context=response_context,
                                                   continue_conversation=False).event())
                elif (plan.kind == "error" and has_session and
                      (reason := next((i for i in plan.issues if i in _SPOKEN_FAILURES), None))):
                    # The HA bridge replaces Wyoming Error text. Give it only a
                    # fixed spoken failure message, never the upstream response.
                    partial = any(r.get("status") == "accepted" for r in plan.results)
                    message = ("Una parte dei comandi è stata accettata. " if partial else "")
                    await self.write_event(Handled(
                        text=message + _SPOKEN_FAILURES[reason], context=response_context,
                        continue_conversation=False,
                    ).event())
                elif plan.kind == "error":
                    await self.write_event(Error(
                        text=plan.text, code="handle-error"
                    ).event())
                elif not has_session and plan.kind in ("reply", "clarify"):
                    await self.write_event(NotHandled(
                        text=plan.text, context=response_context
                    ).event())
                else:
                    await self.write_event(Handled(
                        text=plan.text, context=response_context,
                        continue_conversation=has_session and (
                            plan.kind == "clarify" or getattr(plan, "_listen_for_followup", False)),
                    ).event())
            except Exception:
                _LOGGER.exception("Unexpected error during handling")
                await self.write_event(
                    Error(
                        text="Unexpected error during handling", code="handle-error"
                    ).event()
                )

            return True

        return True

    async def _write_info(self) -> None:
        if self._info_event is not None:
            await self.write_event(self._info_event)
            return

        info = Info(
            handle=[
                HandleProgram(
                    name=APP_SLUG,
                    attribution=Attribution(
                        "Open Home Foundation Voice", "https://github.com/OHF-Voice"
                    ),
                    installed=True,
                    description=APP_NAME,
                    version=APP_VERSION,
                    models=[
                        HandleModel(
                            name="gemma4",
                            attribution=Attribution(
                                "Google DeepMind",
                                "https://deepmind.google/models/gemma/gemma-4/",
                            ),
                            installed=True,
                            description="gemma4",
                            version="",
                            languages=[],  # all languages
                        )
                    ],
                    supports_home_control=True,
                )
            ],
        )

        self._info_event = info.event()
        await self.write_event(self._info_event)

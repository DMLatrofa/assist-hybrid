"""References are scoped to the pipeline task and its HA chat session."""
import asyncio
from contextvars import ContextVar
from dataclasses import dataclass
import secrets


@dataclass(frozen=True)
class Reference:
    owner: asyncio.Task
    conversation_id: str
    turn_id: str
    token: str


current = ContextVar("script_agent_audio", default=None)


def new_reference(session_id):
    try:
        task = asyncio.current_task()
    except RuntimeError:
        return None
    if not task or not isinstance(session_id, str) or not session_id or len(session_id) > 128:
        return None
    return Reference(task, session_id, secrets.token_urlsafe(24), secrets.token_urlsafe(32))


def claim(session_id):
    ref = current.get()
    if not ref or ref.owner is not asyncio.current_task() or ref.conversation_id != session_id:
        return None
    current.set(None)
    return ref

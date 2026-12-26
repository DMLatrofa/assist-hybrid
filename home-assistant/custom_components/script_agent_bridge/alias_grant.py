"""One-time authorization from a Home Assistant conversation turn."""

import asyncio
import secrets
from contextlib import asynccontextmanager
from dataclasses import dataclass

from homeassistant.components import websocket_api

try:
    import probatio as validation
except ImportError:
    import voluptuous as validation

_DATA_ALIAS_GRANTS = "script_agent_bridge.alias_grants"
_DATA_ALIAS_QUESTIONS = "script_agent_bridge.alias_questions"
_GRANT_MAX_AGE = 30
_TURN_FIELDS = ("conversation_id", "turn_id", "device_id", "satellite_id")


@dataclass
class _AliasGrant:
    user_id: str
    bindings: dict[str, str]
    deadline: float
    previous_turn: str
    verified: bool = False
    asked: bool = False


def async_register_alias_grants(hass):
    """Register the command once for this Home Assistant instance."""
    if _DATA_ALIAS_GRANTS not in hass.data:
        websocket_api.async_register_command(hass, _async_claim_alias)
        hass.data[_DATA_ALIAS_GRANTS] = {}
        hass.data[_DATA_ALIAS_QUESTIONS] = {}


@asynccontextmanager
async def async_alias_grant(hass, session, user_input, context):
    """Attach a grant for the authenticated user while the bridge turn is active."""
    questions = hass.data[_DATA_ALIAS_QUESTIONS]
    key = session.conversation_id
    previous = questions.pop(key, None)
    if previous:
        previous[1].cancel()
    user_id = getattr(user_input.context, "user_id", None)
    if (
        not isinstance(user_id, str)
        or not user_id
        or user_id != getattr(session, "user_id", None)
    ):
        yield
        return

    if not context.get("turn_id"):
        context["turn_id"] = secrets.token_urlsafe(24)
    token = secrets.token_urlsafe(32)
    context["alias_grant"] = token

    bindings = {field: context.get(field, "") for field in _TURN_FIELDS}
    bindings["text"] = user_input.text
    loop = asyncio.get_running_loop()
    grant = _AliasGrant(user_id, bindings, loop.time() + _GRANT_MAX_AGE,
                        previous[0] if previous else "")
    pending = hass.data[_DATA_ALIAS_GRANTS]
    pending[token] = grant
    expiry = loop.call_at(grant.deadline, pending.pop, token, None)
    try:
        yield grant
        # A queued or disconnected turn cannot confirm an unseen question.
        if grant.verified and grant.asked:
            old = questions.pop(key, None)
            if old:
                old[1].cancel()
            questions[key] = (bindings["turn_id"], loop.call_later(60, questions.pop, key, None))
    finally:
        grant.deadline = 0
        expiry.cancel()
        pending.pop(token, None)


@websocket_api.websocket_command(
    {
        validation.Required("type"): "script_agent_bridge/claim_alias",
        **{
            validation.Required(field): str
            for field in ("grant", *_TURN_FIELDS, "text", "account", "confirm_turn")
        },
    }
)
@websocket_api.async_response
async def _async_claim_alias(hass, connection, msg):
    """Redeem a grant against the original turn and current administrator status."""
    grant = hass.data[_DATA_ALIAS_GRANTS].pop(msg["grant"], None)
    loop = asyncio.get_running_loop()
    allowed = False
    if (
        grant is not None
        and loop.time() < grant.deadline
        and msg["account"] == "admin"
        and (not msg["confirm_turn"] or msg["confirm_turn"] == grant.previous_turn)
        and all(msg[field] == value for field, value in grant.bindings.items())
    ):
        user = await hass.auth.async_get_user(grant.user_id)
        allowed = (
            user is not None
            and user.id == grant.user_id
            and user.is_active is True
            and user.system_generated is False
            and user.is_admin is True
            and loop.time() < grant.deadline
        )
        grant.verified = allowed
    connection.send_result(msg["id"], allowed)

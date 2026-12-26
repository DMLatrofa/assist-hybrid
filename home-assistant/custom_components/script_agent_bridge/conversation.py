"""Paired conversation entity for the Script Agent Wyoming handler."""
from homeassistant.components import conversation
from homeassistant.const import CONF_HOST, CONF_PORT, MATCH_ALL
from homeassistant.helpers import chat_session, intent
from wyoming.asr import Transcript
from wyoming.client import AsyncTcpClient
from wyoming.error import Error
from wyoming.handle import Handled, NotHandled

from .alias_grant import async_alias_grant
from .correlation import claim


async def async_setup_entry(hass, entry, async_add_entities):
    async_add_entities([BridgeConversation(entry)])


class BridgeConversation(conversation.ConversationEntity):
    _attr_name = "Script Agent bridge"
    _attr_has_entity_name = True
    _attr_supported_features = conversation.ConversationEntityFeature.CONTROL

    def __init__(self, entry):
        self._attr_unique_id = entry.entry_id + "-conversation"
        self.host, self.port = entry.data[CONF_HOST], entry.data[CONF_PORT]

    @property
    def supported_languages(self):
        return MATCH_ALL

    async def async_process(self, user_input):
        response = intent.IntentResponse(language=user_input.language)
        continuation = False
        with (
            chat_session.async_get_chat_session(
                self.hass, user_input.conversation_id, context=user_input.context
            ) as session,
            conversation.async_get_chat_log(self.hass, session, user_input) as chat_log,
        ):
            context = {"conversation_id": session.conversation_id}
            if user_input.device_id:
                context["device_id"] = user_input.device_id
            if user_input.satellite_id:
                context["satellite_id"] = user_input.satellite_id
            ref = claim(session.conversation_id)
            if ref:
                context.update(script_agent_audio=1, turn_id=ref.turn_id, audio_token=ref.token)
            try:
                async with (
                    async_alias_grant(self.hass, session, user_input, context) as grant,
                    AsyncTcpClient(
                        self.host, self.port, connect_timeout=10, read_timeout=300
                    ) as client,
                ):
                    await client.write_event(Transcript(user_input.text, context=context,
                                                        language=user_input.language).event())
                    while (event := await client.read_event()) is not None:
                        if Handled.is_type(event.type):
                            handled = Handled.from_event(event)
                            response.async_set_speech(handled.text or "")
                            continuation = bool(handled.continue_conversation)
                            if grant and continuation and handled.text:
                                grant.asked = (handled.context or {}).get("alias_question") is True
                            break
                        if NotHandled.is_type(event.type) or Error.is_type(event.type):
                            response.async_set_error(intent.IntentResponseErrorCode.FAILED_TO_HANDLE,
                                                     "Script Agent could not handle the request.")
                            break
                    else:
                        response.async_set_error(intent.IntentResponseErrorCode.UNKNOWN,
                                                 "Script Agent disconnected.")
            except (OSError, TimeoutError):
                response.async_set_error(intent.IntentResponseErrorCode.UNKNOWN,
                                         "Script Agent is unavailable.")
            speech = response.speech.get("plain", {}).get("speech")
            if speech:
                chat_log.async_add_assistant_content_without_tools(
                    conversation.AssistantContent(agent_id=user_input.agent_id, content=speech))
        return conversation.ConversationResult(response=response,
                                               conversation_id=session.conversation_id,
                                               continue_conversation=continuation)

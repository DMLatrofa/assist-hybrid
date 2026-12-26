"""Send PCM to the Script Agent STT endpoint, preserving a turn reference."""
import asyncio

from homeassistant.components import stt
from homeassistant.const import CONF_HOST, CONF_PORT
from homeassistant.helpers import chat_session
from wyoming.asr import Transcribe, Transcript
from wyoming.audio import AudioStart, AudioChunk, AudioStop
from wyoming.client import AsyncTcpClient
from wyoming.error import Error
from wyoming.event import Event

from .correlation import current, new_reference


async def discard_unused(host, port, ref):
    try:
        async with asyncio.timeout(5):
            async with AsyncTcpClient(host, port, connect_timeout=3) as client:
                await client.write_event(Event("script-agent-discard", {
                    "conversation_id": ref.conversation_id, "turn_id": ref.turn_id,
                    "audio_token": ref.token}))
    except (OSError, TimeoutError):
        pass  # The server also expires unclaimed recordings.


async def async_setup_entry(hass, entry, async_add_entities):
    async_add_entities([BridgeStt(entry)])


class BridgeStt(stt.SpeechToTextEntity):
    _attr_name = "Script Agent bridge"
    _attr_has_entity_name = True
    supported_languages = ["it", "en"]
    supported_formats = [stt.AudioFormats.WAV]
    supported_codecs = [stt.AudioCodecs.PCM]
    supported_bit_rates = [stt.AudioBitRates.BITRATE_16]
    supported_sample_rates = [stt.AudioSampleRates.SAMPLERATE_16000]
    supported_channels = [stt.AudioChannels.CHANNEL_MONO]
    audio_processing = stt.SpeechAudioProcessing(
        requires_external_vad=True,
        prefers_auto_gain_enabled=True,
        prefers_noise_reduction_enabled=True,
    )

    def __init__(self, entry):
        self._attr_unique_id = entry.entry_id + "-stt"
        self.host, self.port = entry.data[CONF_HOST], entry.data[CONF_PORT]

    async def async_process_audio_stream(self, metadata, stream):
        current.set(None)
        session = chat_session.current_session.get()
        ref = new_reference(session.conversation_id if session else None)
        context = {"script_agent_audio": 1}
        if ref:
            context.update(conversation_id=ref.conversation_id, turn_id=ref.turn_id,
                           audio_token=ref.token)
        else:
            # No trustworthy session identity. Transcribe without retention.
            import secrets
            context.update(turn_id=secrets.token_urlsafe(24), audio_token=secrets.token_urlsafe(32))
        try:
            async with AsyncTcpClient(self.host, self.port, connect_timeout=10,
                                      read_timeout=125) as client:
                await client.write_event(Transcribe(language=metadata.language, context=context).event())
                await client.write_event(AudioStart(16000, 2, 1).event())
                total = 0
                async for audio in stream:
                    total += len(audio)
                    if total > 960000:
                        return stt.SpeechResult(None, stt.SpeechResultState.ERROR)
                    await client.write_event(AudioChunk(16000, 2, 1, audio).event())
                await client.write_event(AudioStop().event())
                while (event := await client.read_event()) is not None:
                    if Transcript.is_type(event.type):
                        text = Transcript.from_event(event).text
                        if ref:
                            current.set(ref)
                            host, port = self.host, self.port
                            ref.owner.add_done_callback(
                                lambda _: asyncio.create_task(discard_unused(host, port, ref)))
                        return stt.SpeechResult(text, stt.SpeechResultState.SUCCESS)
                    if Error.is_type(event.type):
                        break
        except (OSError, TimeoutError):
            pass
        return stt.SpeechResult(None, stt.SpeechResultState.ERROR)

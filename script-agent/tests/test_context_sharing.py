"""Cross the provider boundary only with explicitly selected session data."""
import json
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock

from conversation import ConversationCoordinator
from providers import ChatRouter, OpenAIProvider, ProviderConfig, ProviderError, bounded_history
from test_fast_areas import area_setup
from test_phase7_planning import InlineExecutor


def config(**extra):
    return ProviderConfig.parse(dict(mode="hybrid", chat=dict(
        kind="api", endpoint="https://api.deepseek.com", model="deepseek-flash"), **extra))


class SharingTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.state, _ = area_setup()
        self.state.llama_executor = InlineExecutor()
        self.state.hass = SimpleNamespace(call_service=AsyncMock())
        self.state.recognizer = SimpleNamespace(get_tool_calls=lambda *_: ([], "nessuna proposta"))
        self.coordinator = ConversationCoordinator(self.state)
        self.sent = []

        def send(profile, payload):
            self.sent.append(payload)
            if profile.model == "bad":
                raise ProviderError("unavailable")
            return {"choices": [{"message": {"content": "Risposta di prova"}}]}

        self.factory = lambda profile: OpenAIProvider(profile, transport=send)
        self.enable(config(deepseek_home_context=True))

    def enable(self, cfg):
        self.state.provider_config = cfg
        self.state.chat_router = ChatRouter(cfg, factory=self.factory)

    async def turn(self, message, session="a", dry=False):
        return await self.coordinator.handle(session, message, "it", dry_run=dry)

    async def test_history_contains_only_approved_labels_and_correct_status_in_order(self):
        await self.turn("Come si forma la neve?")
        first = await self.turn("Accendi la luce in studio Hobby")
        self.assertEqual(first.kind, "accepted")
        await self.turn("Spegni la luce in studio Hobby", dry=True)
        self.assertEqual(len(self.sent), 1)
        await self.turn("Cosa ti ho chiesto finora?")
        payload = self.sent[-1]
        self.assertNotIn("tools", payload)
        contents = [m["content"] for m in payload["messages"]]
        self.assertIn("Come si forma la neve?", contents[1])
        self.assertIn("Studio Hobby", contents[3])
        self.assertIn("accettat", contents[4].lower())
        self.assertIn("simula", contents[6].lower())
        self.assertIn("finora", contents[-1])
        for leak in ("script.", "studio_hobby", "regola_luminosita", "luminosita", "satellite"):
            self.assertNotIn(leak, json.dumps(payload))
        await self.turn("Come si forma la neve?", session="b")
        self.assertEqual(len(self.sent[-1]["messages"]), 2)
        self.state.hass.call_service.assert_awaited_once()

    async def test_unknown_result_is_not_success_and_raw_data_never_leaves(self):
        self.state.hass.call_service.side_effect = TimeoutError()
        await self.turn("Accendi la luce in studio")
        session = self.coordinator.store.get("a")
        session.record("light.privata id-token-privato", "audio segreto", "clarify")
        await self.turn("Come si forma la neve?")
        msg = str(self.sent[-1])
        self.assertIn("incerto", msg.lower())
        for leak in ("light.privata", "id-token-privato", "audio segreto", "regola_luminosita"):
            self.assertNotIn(leak, msg)

    async def test_fallback_does_not_receive_a_home_summary_or_its_echo(self):
        raw = config(deepseek_home_context=True).public()
        raw["chat"]["model"] = "bad"
        raw["chat_fallback"] = dict(kind="api", model="other", endpoint="https://example.org")
        self.enable(ProviderConfig.parse(raw))
        await self.turn("Accendi la luce in studio Hobby")
        self.coordinator.store.get("a").record("Domanda", "Eco privata", "chat")
        await self.turn("Come si prepara il riso?")
        self.assertEqual(len(self.sent), 2)
        self.assertIn("Studio Hobby", str(self.sent[0]))
        self.assertNotIn("Hobby", str(self.sent[1]))
        self.assertNotIn("Eco privata", str(self.sent[1]))

    async def test_technical_ids_are_removed_from_generic_messages_and_responses(self):
        self.state.chat_router.instructions = SimpleNamespace(
            context=lambda text: "Rispondi brevemente. Riferimento script.privato")
        session = self.coordinator.store.get("a")
        session.record("light.privata sensor.123abc", "studio_hobby 1122ffee001122ffee001122ffee1122", "chat")
        result = await self.turn("Cosa ho fatto prima?")
        self.assertEqual(result.source, "chat")
        message = str(self.sent[-1])
        self.assertIn("Rispondi brevemente", message)
        for leak in ("light.privata", "studio_hobby", "1122ffee", "sensor.123abc", "script.privato"):
            self.assertNotIn(leak, message)

    async def test_revised_temperature_keeps_resolved_room_value_and_simulation(self):
        from test_action_validation import climate_state
        state = climate_state()
        state.tools["temperature"].tool["function"]["parameters"]["properties"]["temperatura"] = {
            "type": "number", "minimum": 10, "maximum": 35}
        state.provider_config = self.state.provider_config
        state.chat_router = self.state.chat_router
        state.llama_executor = InlineExecutor()
        state.recognizer = self.state.recognizer
        self.coordinator = ConversationCoordinator(state)
        for text in ("Mettiamo 22 gradi", "Lo studio", "È a 21 gradi", "Sì"):
            await self.turn(text, dry=True)
        await self.turn("Cosa ho fatto finora?", dry=True)
        contents = [m["content"] for m in self.sent[-1]["messages"]]
        self.assertEqual(contents[1], "Imposta Studio a 22 gradi")
        self.assertEqual(contents[3], "Imposta Studio a 21 gradi")
        self.assertIn("simula", contents[4].lower())

    async def test_exact_last_command_uses_recorded_status_without_model_inference(self):
        question = "Qual è il mio ultimo comando e qual è stato l’esito?"
        await self.turn("Accendi la luce in studio Hobby", dry=True)
        reply = await self.turn(question, dry=True)
        self.assertEqual(reply.source, "history")
        self.assertIn("Studio Hobby", reply.text)
        self.assertIn("Nessun comando inviato", reply.text)
        self.assertFalse(reply.calls)
        self.assertNotIn("Hobby", (await self.turn(question, session="other")).text)
        await self.turn("Spegni la luce in studio")
        accepted = await self.turn("Qual è stato il mio ultimo comando?")
        self.assertIn("accettato", accepted.text)
        self.assertIn("non verificato", accepted.text)
        self.state.hass.call_service.side_effect = TimeoutError()
        await self.turn("Accendi la luce in studio Hobby")
        self.assertIn("incerto", (await self.turn("Qual è il mio ultimo comando?")).text)
        self.assertEqual(self.state.hass.call_service.await_count, 2)
        self.assertFalse(self.sent)

    async def test_last_command_never_substitutes_an_older_label(self):
        await self.turn("Accendi la luce in studio Hobby", dry=True)
        self.coordinator.store.get("a").record("private", "", "action")
        result = await self.turn("Qual è stato l'esito dell'ultimo comando?", dry=True)
        self.assertEqual(result.source, "history")
        self.assertNotIn("Hobby", result.text)
        self.assertNotIn("private", result.text)
        self.assertIn("Simulazione", result.text)

    def test_explicit_setting_cannot_transfer_to_a_different_endpoint(self):
        self.assertFalse(config().public()["deepseek_home_context"])
        self.assertTrue(config(deepseek_home_context=True).public()["deepseek_home_context"])
        for value in ("true", 1, None):
            with self.assertRaises(ValueError):
                config(deepseek_home_context=value)
        changed = config(deepseek_home_context=True).public()
        changed["chat"]["endpoint"] = "https://api.deepseek.com.example.org"
        with self.assertRaises(ValueError):
            ProviderConfig.parse(changed)

    def test_twelve_turns_are_retained_without_forwarding_structured_fields(self):
        history = [dict(user=f"frase {i}", assistant="testo" * 115, targets=["light.secret"],
                        actions=[{"script": "script.secret"}]) for i in range(12)]
        self.assertLessEqual(len(bounded_history(history)), 16)
        result = bounded_history(history, extended=True)
        self.assertEqual(len(result), 24)
        self.assertEqual(result[0]["content"], "frase 0")
        self.assertEqual(result[-1]["content"], "testo" * 115)
        self.assertNotIn("secret", str(result))

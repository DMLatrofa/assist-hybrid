"""Color commands use one HA selector and never widen to the room."""
import unittest

from action_validation import validate_proposals
from conversation import ConversationCoordinator
from models import Entity
from studio_palette import ALIASES, PALETTE
from test_named_devices import DESK, adapter
from test_studio_white import SCRIPT as WHITE, fixture as white_fixture

SCRIPT = "script_agent_colore_studio"
PHRASE = "Luce studio magenta."
MAGENTA = (SCRIPT, {"target": "scrivania", "tonalita": 300, "saturazione": 100})
SHADE = "Luce studio viola tendente al rosa"


def fixture():
    state = white_fixture()
    color = adapter(SCRIPT, {"scrivania": [DESK]}, [DESK])
    params = color.tool["function"]["parameters"]
    params["properties"].pop("action")
    params["properties"]["tonalita"] = {"type": "number", "minimum": 0, "maximum": 359}
    params["properties"]["saturazione"] = {"type": "number", "minimum": 1, "maximum": 100}
    params["required"] = ["target", "tonalita", "saturazione"]
    color.exposed = False
    color.capability_domains = {"light"}
    color.intent_actions = {"set": {}}
    state.tools[SCRIPT] = color
    return state


class ColorTests(unittest.IsolatedAsyncioTestCase):
    async def test_literal_names_variants_and_repeated_command(self):
        state = fixture()
        coord = ConversationCoordinator(state)
        for text, expected in [
            (PHRASE, "magenta"), ("luce studio magenta", "magenta"),
            ("Luce magenta nello studio!", "magenta"),
            ("Imposta la luce dello studio su magenta", "magenta"),
            ("Accendi la luce in studio color magenta", "magenta"),
            ("Metti la lampada dello studio di colore magenta", "magenta"),
            ("luce studio, magenta.", "magenta"),
            ("Scrivania fucsia", "magenta"),
            *((f"luce studio {word}", key) for word, key in ALIASES.items()),
            *((f"luce studio {key}", key) for key in PALETTE),
        ]:
            plan = await coord.handle("color", text, "it-IT", dry_run=True)
            self.assertEqual(plan.kind, "action", (text, plan.issues))
            self.assertEqual(plan.targets, (DESK,))
            hue, saturation = PALETTE[expected]
            self.assertEqual([(c.tool_id, c.variables) for c in plan.calls],
                             [(SCRIPT, {"target": DESK, "tonalita": hue, "saturazione": saturation})])
            self.assertIn(expected, plan._command)
            self.assertNotIn(DESK, plan._command)
        state.hass.call_service.assert_not_called()
        state.recognizer.get_tool_calls_with_history.assert_not_called()
        state.recognizer.llm.create_chat_completion.assert_not_called()

    async def test_free_shade_only_local_model_immediate_and_replay_safe(self):
        state = fixture()
        ask = state.recognizer.llm.create_chat_completion
        ask.return_value = {"choices": [{"message": {"content": "#ff33cc"}, "finish_reason": "stop"}]}
        coord = ConversationCoordinator(state)
        for _ in range(2):
            plan = await coord.handle("color", SHADE, "it", turn_id="once")
            self.assertEqual(plan.kind, "accepted", (plan.issues, plan.text))
            self.assertIn("viola tendente al rosa", plan._command)
        ask.assert_called_once()
        self.assertNotIn("tools", ask.call_args.kwargs)
        self.assertNotIn("studio", str(ask.call_args.kwargs).lower())
        state.recognizer.get_tool_calls_with_history.assert_not_called()
        state.hass.call_service.assert_awaited_once()
        self.assertEqual(plan.calls[0].variables, {"target": DESK, "tonalita": 315, "saturazione": 80})

    async def test_invalid_or_unclear_interpretation_cannot_trigger_action(self):
        state = fixture()
        state.recognizer.llm.create_chat_completion.return_value = {
            "choices": [{"message": {"content": "#ff0000"}, "finish_reason": "stop"}]}
        incorrect = await ConversationCoordinator(state).handle("bad", "Luce studio giallo acceso", "it")
        self.assertEqual(incorrect.kind, "clarify")
        state.hass.call_service.assert_not_awaited()
        for output in ("?", "green", "#ffffff", "#000000", "#00ff00", "#f0f",
                       "#ff33cc, #ffaaff", "turn_on #ff33cc", {"entity_id": DESK}):
            s = fixture()
            s.recognizer.llm.create_chat_completion.return_value = {
                "choices": [{"message": {"content": output}, "finish_reason": "stop"}]}
            plan = await ConversationCoordinator(s).handle("bad", SHADE, "it")
            self.assertEqual(plan.kind, "clarify", output)
            s.hass.call_service.assert_not_awaited()
        s = fixture()
        s.provider_config.tools.kind = "api"
        plan = await ConversationCoordinator(s).handle("api", SHADE, "it")
        self.assertEqual(plan.kind, "clarify")
        s.recognizer.llm.create_chat_completion.assert_not_called()
        s.recognizer.get_tool_calls_with_history.assert_not_called()
        s.hass.call_service.assert_not_awaited()

    async def test_restore_model_even_on_error_and_revalidate_cached_color(self):
        state = fixture()
        coord = ConversationCoordinator(state)
        llm = state.recognizer.llm
        llm.create_chat_completion.side_effect = [
            RuntimeError("model failed"),
            {"choices": [{"message": {"content": "#ff33cc"}, "finish_reason": "stop"}]},
        ]
        failed = await coord.handle("first", SHADE, "it", dry_run=True)
        self.assertEqual(failed.kind, "clarify")
        llm.load_state.assert_called_once_with(llm.save_state.return_value)
        for key in ("first", "second"):
            ok = await coord.handle(key, SHADE, "it", dry_run=True)
            self.assertEqual(ok.targets, (DESK,))
        state.tools[SCRIPT].exposed = True
        bad = await coord.handle("third", SHADE, "it", dry_run=True)
        self.assertFalse(bad.calls)
        self.assertEqual(llm.load_state.call_count, 2)
        self.assertEqual(llm.create_chat_completion.call_count, 2)
        state.hass.call_service.assert_not_awaited()

    async def test_hue_moves_towards_accent_including_across_zero(self):
        for phrase, code, expected in [
                ("blu con una punta di viola", "#4a77ff", range(241, 252)),
                ("blu che tende al viola", "#4a77ff", range(241, 285)),
                ("rosso tendente all’arancione", "#ff0011", range(1, 30)),
                ("rosso con una punta di magenta", "#ff0044", range(345, 360))]:
            state = fixture()
            state.recognizer.llm.create_chat_completion.return_value = {
                "choices": [{"message": {"content": code}, "finish_reason": "stop"}]}
            plan = await ConversationCoordinator(state).handle("s", "Luce studio " + phrase,
                                                               "it", dry_run=True)
            self.assertEqual(plan.kind, "action", phrase)
            self.assertIn(plan.calls[0].variables["tonalita"], expected, phrase)
            state.hass.call_service.assert_not_awaited()

    async def test_free_shades_keep_brightness_and_only_change_the_bulb(self):
        for phrase, code in [("verde menta", "#52eeaf"), ("color tramonto", "#ff6030"),
                             ("un viola che tende al rosa", "#ff33cc"), ("lavanda", "#afa7e9"),
                             ("blu con una punta di viola", "#4500ff"), ("rosa pastello", "#ffb9cf")]:
            s = fixture()
            s.recognizer.llm.create_chat_completion.return_value = {
                "choices": [{"message": {"content": code}, "finish_reason": "stop"}]}
            plan = await ConversationCoordinator(s).handle("preview", "Luce studio " + phrase,
                                                            "it", dry_run=True)
            self.assertEqual(plan.kind, "action", (phrase, plan.issues))
            self.assertEqual(plan.targets, (DESK,))
            self.assertEqual(set(plan.calls[0].variables), {"target", "tonalita", "saturazione"})
            s.hass.call_service.assert_not_awaited()

    async def test_target_conflict_ambiguity_and_tool_model_are_blocked(self):
        for text in ("Luce studio Hobby magenta", "Accendi la luce studio blu o rossa",
                     "Accendi scrivania al tramonto", "Luce studio accesa al tramonto",
                     "Luce studio rosso caldo freddo", "Luce studio rosso chiaro scuro",
                     "Luce studio rosso con una punta", "Luce studio rosso più",
                     "Luce studio rosso smeraldo", "Luce studio rosso sul",
                     "Luce studio magenta e blu", "Luce studio verde al 50%", "Luce studio blu?",
                     "Non mettere luce studio magenta",
                     "Luce studio color blu oppure viola", "Spegni luce studio magenta", PHRASE):
            s = fixture()
            s.recognizer.get_tool_calls_with_history.return_value = ([MAGENTA], "")
            s.recognizer.llm.create_chat_completion.return_value = {
                "choices": [{"message": {"content": "#ff00ff"}, "finish_reason": "stop"}]}
            plan = await ConversationCoordinator(s).handle("bad", text, "en" if text == PHRASE else "it")
            self.assertFalse(plan.calls, text)
            s.recognizer.llm.create_chat_completion.assert_not_called()
            s.hass.call_service.assert_not_awaited()

    async def test_fixed_palette_color_can_be_combined_with_a_distinct_light(self):
        state = fixture()
        plan = await ConversationCoordinator(state).handle(
            "batch", "Luce studio viola e spegni il bagno", "it", dry_run=True)
        self.assertEqual(plan.kind, "action", plan.issues)
        self.assertEqual(plan.targets, (DESK, "light.bagno_principale"))
        self.assertEqual([call.variables for call in plan.calls], [
            {"target": DESK, "tonalita": 285, "saturazione": 100},
            {"target": "light.bagno_principale", "action": "off"},
        ])
        state.recognizer.llm.create_chat_completion.assert_not_called()
        state.hass.call_service.assert_not_awaited()

    async def test_phrase_counts_as_complete_even_after_request_to_repeat(self):
        state = fixture()
        coord = ConversationCoordinator(state)
        coord._session("retry").require_full_command = True
        color = await coord.handle("retry", PHRASE, "it", dry_run=True)
        self.assertEqual(color.targets, (DESK,), color.text)
        white = await coord.handle("retry", "Luce studio bianca", "it", dry_run=True)
        self.assertEqual(white.calls[0].tool_id, WHITE)
        self.assertEqual(white.calls[0].variables, {"target": DESK, "kelvin": 2700})
        hobby = await coord.handle("retry", "Accendi studio Hobby", "it", dry_run=True)
        self.assertEqual(hobby.targets, ("light.esempio_hobby",))
        self.assertNotEqual(hobby.calls[0].tool_id, SCRIPT)
        state.hass.call_service.assert_not_called()

    async def test_no_model_or_duplicate_dispatch_in_api_profile(self):
        state = fixture()
        state.provider_config.tools.kind = "api"
        coord = ConversationCoordinator(state)
        for _ in range(2):
            plan = await coord.handle("api", PHRASE, "it", turn_id="first")
            self.assertEqual(plan.kind, "accepted", plan.issues)
        state.hass.call_service.assert_awaited_once()
        args = state.hass.call_service.await_args.kwargs
        self.assertEqual(args["target"], {"entity_id": "script." + SCRIPT})
        self.assertEqual(args["service_data"]["variables"], {**MAGENTA[1], "target": DESK})
        self.assertEqual(args["availability"].required, (DESK,))
        state.recognizer.get_tool_calls_with_history.assert_not_called()

    def test_denies_unsafe_requests_and_substitutions(self):
        state = fixture()
        for text in ("Non mettere luce studio magenta", "Luce studio Hobby magenta",
                     "Luce studio magenta e blu", "Spegni luce studio magenta", "Luce studio magenta?",
                     "Luce studio magenta 80%", "Luce studio bianca", "Luce studio",
                     "Luce magenta", "scrivania", "magenta", "Accendi scrivania",
                     "Script Agent Colore Studio scrivania magenta", "Imposta studio a 22 gradi"):
            self.assertTrue(validate_proposals(state, text, [MAGENTA])[1], text)
        for wrong in ([MAGENTA, MAGENTA],
                      [(SCRIPT, {**MAGENTA[1], "tonalita": 240})],
                      [(SCRIPT, {**MAGENTA[1], "tonalita": 300.0})],
                      [(SCRIPT, {**MAGENTA[1], "brightness": 255})],
                      [(SCRIPT, {**MAGENTA[1], "target": "esempio_hobby"})],
                      [(WHITE, {"target": "scrivania", "kelvin": 2700})],
                      [("assist_scrivania", {"target": "scrivania", "action": "on"})]):
            self.assertTrue(validate_proposals(state, PHRASE, wrong)[1])

    async def test_rejects_stale_selector_and_collisions_without_model_retry(self):
        for fault in ("selector", "unsupported", "missing", "collision", "switch", "group",
                      "public", "unexposed", "moved", "alias", "other", "unmapped"):
            s = fixture()
            info = s.hass_info
            lamp = info.entities[DESK]
            tool = s.tools[SCRIPT]
            if fault == "selector":
                tool.tool["function"]["parameters"]["properties"]["tonalita"]["maximum"] = 360
            elif fault == "unsupported":
                lamp.attributes["supported_color_modes"] = ["color_temp"]
            elif fault == "missing":
                del s.tools[SCRIPT]
            elif fault == "collision":
                info.catalog_entities["light.b"] = Entity("light.b", "Luce studio magenta")
            elif fault == "switch":
                info.entities["switch.luce_studio"] = info.catalog_entities["switch.luce_studio"]
            elif fault == "group":
                lamp.platform = "group"
            elif fault == "public":
                tool.exposed = True
            elif fault == "unexposed":
                del info.entities[DESK]
            elif fault == "moved":
                lamp.area_id = "studio_hobby"
            elif fault == "alias":
                s.overrides.names.by_kind["entity"][DESK] = ["altro"]
            elif fault == "other":
                tool.field_targets["target"].append("light.esempio_hobby")
            elif fault == "unmapped":
                tool.name_map["target"]["scrivania"] = ["light.esempio_hobby"]
            plan = await ConversationCoordinator(s).handle("bad", PHRASE, "it")
            self.assertNotIn(plan.kind, ("accepted", "action"), fault)
            s.hass.call_service.assert_not_called()
            s.recognizer.get_tool_calls_with_history.assert_not_called()

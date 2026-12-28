"""Model proposals must never turn into arbitrary HA calls."""
import json
import unittest
from itertools import product
from unittest.mock import Mock

from conversation import ConversationCoordinator
from providers import OpenAIProvider, ProviderConfig, ToolAdapter
from test_light_levels import HOBBY
from test_named_devices import CORRIDOR, DESK, KITCHEN, SALONE
from test_verified_phrasing import catalog


def choose(kind, label, op, **args):
    def make(rows):
        choices = [r for r in rows if r["kind"] == kind and label in r["names"]]
        assert len(choices) == 1, (kind, label, choices)
        return {"id": choices[0]["id"], "op": op, **args}
    return make


def attach(state, mode, *choices):
    state.provider_config = ProviderConfig.parse({"mode": "hybrid", "tools": {"kind": "chatgpt", "model": "gpt-6-luna"},
                                                 "catalog_mode": mode})
    def select(text, lang, history, rows):
        return [("propose", {"actions": [choice(rows) for choice in choices]})], ""
    state.recognizer = Mock()
    state.recognizer.get_catalog_plan.side_effect = select
    return ConversationCoordinator(state)


class CatalogTests(unittest.IsolatedAsyncioTestCase):
    async def test_shared_switch_stays_local_for_each_heated_room(self):
        rooms = (
            ("in studio", "in the study", DESK, "studio"),
            ("nello studio hobby", "in the second study", HOBBY, "studio_hobby"),
            ("nel salone", "in the living room", SALONE, "soggiorno"),
            ("in corridoio", "in the hallway", CORRIDOR, "corridoio"),
            ("in bagno", "in the bathroom", "light.bagno_principale", "bagno"),
            ("in camera", "in the bedroom", "light.camera_principale", "camera_da_letto"),
        )
        for mode in ("fallback", "standard"):
            state = catalog()
            agent = attach(state, mode)
            for room, op, reverse, radiator in product(rooms, ("on", "off"), (False, True), (False, True)):
                it, en, lamp, zone = room
                targets = (zone, lamp) if reverse else (lamp, zone)
                for lang, verb, light, heat, join, place in (
                    ("it", "Accendi" if op == "on" else "Spegni", "luce",
                     "il termosifone" if radiator else "riscaldamento", "e", it),
                    ("en", f"Turn {op}", "the light", "the radiator" if radiator else "heating", "and", en),
                ):
                    first, second = (heat, light) if reverse else (light, heat)
                    phrase = f"{verb} {first} {join} {second} {place}"
                    with self.subTest(mode=mode, phrase=phrase):
                        plan = await agent.handle(phrase, phrase, lang, dry_run=True)
                        self.assertEqual(plan.kind, "action", plan.issues)
                        self.assertEqual(plan.targets, targets)
                        self.assertEqual([call.variables["action"] for call in plan.calls], [op, op])
                        self.assertFalse(plan.results)
            state.recognizer.get_catalog_plan.assert_not_called()
            state.recognizer.get_tool_calls_with_history.assert_not_called()
            state.hass.call_service.assert_not_called()

    async def test_shared_switch_reaches_both_devices_locally(self):
        for phrase, lang, op, reverse in (
            ("Accendi luce e riscaldamento in studio", "it", "on", False),
            ("Spegni la luce e il riscaldamento nello studio.", "it", "off", False),
            ("Accendi il termosifone e la luce in studio", "it", "on", True),
            ("Turn on the light and heating in the study", "en", "on", False),
            ("Switch off the heating and the light in the study.", "en", "off", True),
        ):
            with self.subTest(phrase=phrase):
                state = catalog()
                agent = attach(state, "fallback")
                plan = await agent.handle("a", phrase, lang, dry_run=True)
                self.assertEqual(plan.kind, "action", plan.issues)
                self.assertEqual(plan.targets, ("studio", DESK) if reverse else (DESK, "studio"))
                self.assertEqual([call.variables["action"] for call in plan.calls], [op, op])
                state.recognizer.get_catalog_plan.assert_not_called()
                state.hass.call_service.assert_not_called()

    async def test_shared_switch_never_executes_only_one_device(self):
        for phrase in ("Accendi luce e riscaldamento", "Accendi luce e riscaldamento in cucina",
                       "Accendi luce e riscaldamento in studio e garage",
                       "Accendi riscaldamento e luce in studio magenta",
                       "Accendi riscaldamento e luce in studio est",
                       "Accendi riscaldamento e luce in studio?",
                       "Accendi luce e riscaldamento in studio e poi spegni la cucina",
                       "Non accendere luce e riscaldamento in studio",
                       "Accendi luce e riscaldamento in studio se fa freddo"):
            with self.subTest(phrase=phrase):
                state = catalog()
                agent = attach(state, "fallback", choose("light", "studio", "on"))
                plan = await agent.handle("a", phrase, "it")
                self.assertFalse(plan.calls)
                state.hass.call_service.assert_not_called()

    async def test_negative_requests_do_not_need_the_catalog(self):
        for mode in ("fallback", "always"):
            state = catalog()
            agent = attach(state, mode, choose("light", "study", "off"))
            for text, lang in (("Don't turn off the study", "en"), ("Non spegnere lo studio.", "it")):
                plan = await agent.handle(text, text, lang)
                self.assertFalse(plan.calls)
            state.recognizer.get_catalog_plan.assert_not_called()
            state.hass.call_service.assert_not_called()

    async def test_level_followup_keeps_the_last_target(self):
        state = catalog()
        agent = attach(state, "always", choose("light", "studio", "on"))
        await agent.handle("a", "Accendi studio", "it", dry_run=True)
        follow = await agent.handle("a", "E al 20%", "it", dry_run=True)
        self.assertEqual(follow.targets, (DESK,))
        self.assertEqual(follow.calls[0].variables["luminosita"], 20)
        state.recognizer.get_catalog_plan.assert_called_once()

    async def test_full_palette_keeps_device_and_values(self):
        state = catalog()
        agent = attach(state, "always", choose("light", "study", "on", color="sky_blue"))
        plan = await agent.handle("a", "Make the study light sky blue", "en", dry_run=True)
        self.assertEqual(plan.targets, (DESK,))
        self.assertEqual(plan.calls[0].variables["tonalita"], 210)

    async def test_fallback_direct_fast_path_checks_ha_once(self):
        from test_home_profile import fixture
        state, _ = fixture()
        agent = attach(state, "fallback")
        result = await agent.handle("room", "Turn on the office", "en")
        self.assertEqual(result.targets, ("light.desk",))
        state.recognizer.get_catalog_plan.assert_not_called()
        state.hass.get_home_info.assert_awaited_once()
        state.hass.call_service.assert_awaited_once()

    async def test_empty_model_answer_does_not_destroy_temperature_clarification(self):
        state = catalog()
        agent = attach(state, "always")
        result = await agent.handle("room", "Imposta a 22 gradi", "it", dry_run=True)
        self.assertEqual(result.kind, "clarify")
        self.assertIn("22", result.text)

    async def test_unexposed_direct_target_stops_before_sharing(self):
        import copy
        from test_home_profile import fixture
        state, _ = fixture()
        agent = attach(state, "always", choose("light", "office", "on"))
        fresh = copy.deepcopy(state.hass_info)
        del fresh.entities["light.lamp"]
        state.hass.get_home_info.return_value = fresh
        plan = await agent.handle("room", "Turn on the office", "en")
        self.assertNotEqual(plan.kind, "action")
        state.recognizer.get_catalog_plan.assert_not_called()
        state.hass.call_service.assert_not_called()

    async def test_read_after_direct_action_preflight_and_fresh_reply(self):
        from test_home_profile import fixture
        for unavailable in (True, False):
            state, _ = fixture()
            agent = attach(state, "always", choose("light", "office", "off"),
                           choose("temperature", "office", "read"))
            temp = state.hass_info.states["sensor.t"]
            if unavailable:
                temp.state = "unavailable"
            async def update(*args, **kwargs):
                temp.state = "19.5"
            state.hass.call_service.side_effect = update
            result = await agent.handle("a", "Turn off the office light and read the office temperature.", "en")
            if unavailable:
                state.hass.call_service.assert_not_called()
            else:
                state.hass.call_service.assert_awaited_once()
                self.assertIn("19.5", result.text)

    async def test_longer_hidden_alias_cannot_be_stripped(self):
        from action_validation import index_assist
        from models import Entity
        for mode in ("fallback", "always"):
            for label, kind, name in (("Study light", "light", "study"), ("Bathroom fan", "fan", "fan")):
                state = catalog()
                state.hass_info.catalog_entities["switch.duplicate"] = Entity("switch.duplicate", label, area_id="cucina")
                state.set_home_info(state.hass_info)
                index_assist(state)
                agent = attach(state, mode, choose(kind, name, "off"))
                plan = await agent.handle("turn", f"Turn off the {label.lower()}.", "en", dry_run=True)
                self.assertFalse(plan.calls, (mode, label))

    async def test_preserve_local_room_followup(self):
        for mode in ("fallback", "always"):
            state = catalog()
            agent = attach(state, mode)
            plan = await agent.handle("turn", "Spegni la luce", "it", dry_run=True)
            self.assertEqual(plan.kind, "clarify")
            answer = await agent.handle("turn", "lo studio", "it", dry_run=True)
            self.assertEqual(answer.targets, (DESK,), mode)

    async def test_preserve_radiator_granularity(self):
        from action_validation import index_assist
        from models import Entity
        for mode in ("fallback", "always"):
            state = catalog()
            state.hass_info.entities["climate.studio2"] = Entity("climate.studio2", "More", area_id="studio")
            state.set_home_info(state.hass_info)
            index_assist(state)
            agent = attach(state, mode, choose("heating", "study", "off"))
            plan = await agent.handle("room", "Turn off the study radiator.", "en", dry_run=True)
            self.assertFalse(plan.calls, mode)

    async def test_private_turns_never_become_catalog_context(self):
        from test_home_profile import fixture
        state, _ = fixture()
        agent = attach(state, "always", lambda _: {"id": "invalid", "op": "on"})
        await agent.handle("home", "Add my prescription to the shopping list", "en")
        await agent.handle("home", "Turn on the office", "en")
        state.recognizer.get_catalog_plan.assert_called_once()
        self.assertNotIn("prescription", str(state.recognizer.get_catalog_plan.call_args))

    async def test_complete_plan_uses_verified_light(self):
        state = catalog()
        agent = attach(state, "always", choose("light", "study", "on", brightness=75))
        result = await agent.handle("a", "Bring the study light up to 75 percent.", "en", dry_run=True)
        self.assertEqual((result.kind, result.targets), ("action", (DESK,)), result.issues)
        self.assertEqual(result.calls[0].variables["luminosita"], 75)
        state.recognizer.get_catalog_plan.assert_called_once()
        state.recognizer.get_tool_calls_with_history.assert_not_called()
        state.hass.call_service.assert_not_called()

    async def test_fallback_keeps_local_commands_and_full_ordered_plan(self):
        state = catalog()
        agent = attach(state, "fallback", choose("light", "kitchen", "off"))
        for text in ("Accendi studio", "Spegni studio e accendi cucina"):
            plan = await agent.handle(text, text, "it", dry_run=True)
            self.assertEqual(plan.kind, "action")
        state.recognizer.get_catalog_plan.assert_not_called()
        result = await agent.handle("new", "Ho finito di cucinare, mi spegni la luce in cucina?", "it",
                                    dry_run=True)
        self.assertEqual((result.kind, result.targets), ("action", (KITCHEN,)))
        state.recognizer.get_catalog_plan.assert_called_once()

    async def test_no_invented_targets_negations_or_extra_writes(self):
        for text, actions in (
                ("Non spegnere lo studio.", [choose("light", "studio", "off")]),
                ("Accendi studio", [choose("light", "kitchen", "on")]),
                ("Spegni nel secondo studio.", [choose("heating", "second study", "off")]),
                ("Accendi studio", [choose("light", "studio", "on"), choose("light", "kitchen", "on")]),
                ("Accendi studio", [lambda _: {"id": DESK, "op": "on"}]),
                ("Accendi studio", [choose("light", "studio", "on", extra="value")]),
                ("Accendi studio", [choose("light", "studio", "on", brightness=True)]),
                ("Luce studio al 30%", [choose("light", "studio", "on", brightness=80)]),
                ("Spegni studio e cucina", [choose("light", "studio", "off")])):
            with self.subTest(text=text):
                state = catalog()
                agent = attach(state, "always", *actions)
                plan = await agent.handle("a", text, "it")
                self.assertIn(plan.kind, ("clarify", "cancelled", "reply"))
                state.hass.call_service.assert_not_called()

    async def test_scoped_context_and_capabilities(self):
        state = catalog()
        agent = attach(state, "always", choose("light", "studio", "on"))
        for key in ["thread", "thread", "new"]:
            await agent.handle(key, "Accendi studio", "it", dry_run=True)
        calls = state.recognizer.get_catalog_plan.call_args_list
        self.assertEqual(len(calls), 3)
        self.assertIn("Accendi studio", str(calls[1].args[2]))
        self.assertFalse(calls[2].args[2])
        rows = calls[0].args[3]
        self.assertNotIn(DESK, str(rows))
        self.assertNotIn("sonoff", str(rows).lower())
        self.assertTrue(any("cucina" in r["names"] and r["kind"] == "light" for r in rows))
        self.assertTrue(any("second study" in r["names"] and r["kind"] == "heating" for r in rows))

    async def test_stale_catalog_rejected(self):
        state = catalog()
        agent = attach(state, "always", choose("light", "studio", "off"))
        original = state.recognizer.get_catalog_plan.side_effect
        def change(*params):
            state.configuration_revision += 1
            return original(*params)
        state.recognizer.get_catalog_plan.side_effect = change
        plan = await agent.handle("a", "Spegni studio", "it")
        self.assertNotIn(plan.kind, ("action", "accepted"))
        state.hass.call_service.assert_not_called()

    async def test_direct_profile_keeps_preview_and_checks_target(self):
        import tempfile
        from test_automatic_home import example
        with tempfile.TemporaryDirectory() as tmp:
            state = example(tmp)
            agent = attach(state, "always", choose("light", "office", "on", brightness=35))
            result = await agent.plan("a", "Could you dim the office light to 35%?", "en")
            self.assertEqual(result.kind, "action", result.issues)
            self.assertEqual(result.preview[0]["target"], "light.desk")
            self.assertEqual(result.preview[0]["data"], {"brightness_pct": 35})
            state.recognizer.get_catalog_plan.assert_called_once()
            state.hass.call_service.assert_not_called()


class ProviderTests(unittest.TestCase):
    def test_complete_catalog_bypasses_legacy_enum_filter(self):
        config = ProviderConfig.parse({"mode":"hybrid", "tools":{"kind":"chatgpt","model":"gpt-6-luna"}})
        payloads = []
        def request(profile, body):
            payloads.append(body)
            return {"choices":[{"message":{"tool_calls":[{"function":{
                "name":"propose","arguments":json.dumps({"actions":[{"id":"d2","op":"on"}]})}}]}}]}
        adapter = ToolAdapter(OpenAIProvider(config.tools, request))
        rows = [dict(id="d1", kind="light", names=["kitchen"], ops=["on","off"]),
                dict(id="d2", kind="light", names=["study"], ops=["on","off"])]
        calls, _ = adapter.backend.get_catalog_plan("Switch the study on", "en", [], rows, "Use light.study")
        self.assertNotIn("light.study", str(payloads[0]))
        self.assertIn("home.propose", str(payloads[0]))
        self.assertEqual(calls, [("propose", {"actions":[{"id":"d2","op":"on"}]})])
        self.assertIn("kitchen", str(payloads[0]))
        self.assertIn("off", str(payloads[0]))

"""Validate and execute a complete list once, in the order it was spoken."""
import asyncio
import unittest
from unittest.mock import AsyncMock

from conversation import ConversationCoordinator
from hass_api import ServiceDispatchError
from test_light_levels import fixture, DESK, HOBBY, FLOOR, CORRIDOR
from test_named_devices import KITCHEN, SALONE, MEMBERS

PAIR = "Accendi il salone e spegni la cucina."
SHARED = "Accendi il salone e la cucina"


class BatchTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.state = fixture()
        self.state.hass.check_services = AsyncMock()
        self.coord = ConversationCoordinator(self.state)

    async def say(self, text, key="chat", **kwargs):
        return await self.coord.handle(key, text, "it", **kwargs)

    async def test_preview_includes_all_calls_and_explicit_command_dispatches_once(self):
        for result in (await self.coord.plan("chat", PAIR, "it"), await self.say(PAIR, dry_run=True)):
            self.assertEqual(result.kind, "action", result.text)
            self.assertEqual(result.source, "batch-run")
            self.assertEqual(result.targets, (SALONE, KITCHEN))
            self.assertEqual(len(result.calls), 2)
            self.assertIn("salone", result.text.casefold())
            self.assertIn("cucina", result.text.casefold())
            self.assertNotIn("light.", result.text)
        self.state.hass.call_service.assert_not_awaited()
        self.state.hass.check_services.assert_not_awaited()
        done = await self.say(PAIR, turn_id="command")
        self.assertEqual(done.kind, "accepted", (done.issues, done.text))
        self.assertEqual(done.targets, (SALONE, KITCHEN))
        self.assertIn("salone", done.text.casefold())
        self.assertIn("cucina", done.text.casefold())
        self.assertIs(await self.say(PAIR, turn_id="command"), done)
        self.state.hass.check_services.assert_awaited_once()
        self.assertEqual([x.kwargs["service_data"]["variables"] for x in
                          self.state.hass.call_service.await_args_list],
                         [{"target": SALONE, "action": "on"}, {"target": KITCHEN, "action": "off"}])
        self.assertNotEqual((await self.say("Sì")).kind, "accepted")
        self.assertEqual(self.state.hass.call_service.await_count, 2)
        recap = await self.say("Qual è il mio ultimo comando?")
        self.assertIn("salone", recap.text.casefold())
        self.assertIn("cucina", recap.text.casefold())

    async def test_combo_in_one_real_dispatch_mock_and_inside_batch(self):
        from test_studio_combo import fixture as combo_fixture, SCRIPT
        state = combo_fixture()
        coord = ConversationCoordinator(state)
        text = "Luce studio magenta al 20%."
        plan = await coord.handle("color", text, "it")
        self.assertEqual(plan.kind, "accepted")
        state.hass.call_service.assert_awaited_once()
        self.assertEqual(plan.calls[0].tool_id, SCRIPT)
        self.assertEqual(plan.calls[0].variables, {"target": DESK, "luminosita": 20,
                                                  "tonalita": 300, "saturazione": 100})
        state.recognizer.get_tool_calls_with_history.assert_not_called()
        white = await coord.handle("white", "Scrivania bianca al venti per cento", "it", dry_run=True)
        self.assertEqual(white.calls[0].variables, {"target": DESK, "luminosita": 20, "kelvin": 2700})
        batch = await coord.handle("list", "Luce studio magenta al 20% e spegni la cucina",
                                    "it", dry_run=True)
        self.assertEqual(batch.kind, "action")
        for word in ("magenta", "20%", "cucina"):
            self.assertIn(word, batch.text)
        self.assertEqual(batch.targets, (DESK, KITCHEN))
        self.assertEqual(batch.calls[0].variables, plan.calls[0].variables)
        state.hass.call_service.assert_awaited_once()

    async def test_mixed_temperature_and_lamp(self):
        from test_room_heating import heating
        state = self.state
        state.tools.update(heating().tools)
        result = await self.say("Metti lo studio a 22 gradi e spegni la cucina", dry_run=True)
        self.assertIn("22 gradi", result.text)
        self.assertIn("cucina", result.text)
        self.assertEqual(result.targets, ("studio", KITCHEN))

    async def test_setpoint_and_heating_control_can_share_one_room(self):
        from test_room_heating import heating, SETPOINT, CONTROL
        self.state.tools.update(heating().tools)
        command = "Metti lo studio a 22 gradi e accendi il riscaldamento nello studio"
        result = await self.say(command)
        self.assertEqual(result.kind, "accepted", result.issues)
        self.assertEqual([(call.tool_id, call.variables) for call in result.calls], [
            (SETPOINT, {"stanza": "studio", "temperatura": 22}),
            (CONTROL, {"stanza": "studio", "action": "on"}),
        ])

    async def test_radiator_and_light_require_verified_targets_for_both(self):
        from test_room_heating import heating, CONTROL
        self.state.tools.update(heating().tools)
        self.state.geometry.entity_areas.update(heating().geometry.entity_areas)
        for text, light, room in (
            ("Accendi la luce e spegni il termosifone nello studio", DESK, "studio"),
            ("Accendi la luce nello studio e spegni il termosifone", DESK, "studio"),
            ("Accendi la luce nello Studio Hobby e spegni il termosifone in studio",
             HOBBY, "studio"),
        ):
            with self.subTest(text=text):
                result = await self.say(text, text, dry_run=True)
                self.assertEqual(result.targets, (light, room), result.issues)
                self.assertEqual(result.calls[1].tool_id, CONTROL)
                self.assertEqual(result.calls[1].variables, {"stanza": room, "action": "off"})
        self.state.geometry.entity_areas["climate.second"] = "studio"
        result = await self.say("Accendi la luce e spegni il termosifone nello studio", dry_run=True)
        self.assertNotEqual(result.kind, "action")
        self.assertFalse(result.calls)
        self.state.hass.call_service.assert_not_awaited()

    async def test_heating_ellipsis_cannot_fall_back_to_lighting(self):
        from test_room_heating import heating
        self.state.tools.update(heating().tools)
        valid = await self.say("Spegni il riscaldamento in studio e salone", dry_run=True)
        self.assertEqual(valid.targets, ("studio", "soggiorno"))
        self.assertTrue(all(c.tool_id == "script_agent_controllo_ambiente" for c in valid.calls))
        for text in ("Spegni il termosifone in studio e salone",
                     "Spegni il riscaldamento in studio e cucina"):
            result = await self.say(text)
            self.assertFalse(result.calls, result.text)
        self.state.hass.call_service.assert_not_awaited()

    async def test_shared_room_for_light_and_heating_preserves_clause_order(self):
        from test_room_heating import heating, CONTROL
        from test_studio_white import SCRIPT as white
        self.state.tools.update(heating().tools)
        for text, reverse in [
                ("Imposta la luce bianca e accendi il riscaldamento nello studio.", False),
                ("Imposta la luce bianca, e accendi il riscaldamento in studio.", False),
                ("Imposta la luce bianca nello studio e accendi il riscaldamento", False),
                ("Accendi il riscaldamento e imposta la luce bianca nello studio", True),
                ("Accendi il riscaldamento nello studio e imposta la luce bianca", True)]:
            with self.subTest(text=text):
                result = await self.say(text, text, dry_run=True)
                self.assertIn("bianco caldo", result.text)
                self.assertEqual(result.text.casefold().count("studio"), 2)
                expected = [(white, {"target": DESK, "kelvin": 2700}),
                            (CONTROL, {"stanza": "studio", "action": "on"})]
                self.assertEqual([(c.tool_id, c.variables) for c in result.calls],
                                 expected[::-1] if reverse else expected)
        self.state.hass.call_service.assert_not_awaited()

    async def test_shared_room_preserves_color_level_and_explicit_targets(self):
        from test_room_heating import heating
        from test_studio_combo import fixture as combo_fixture
        state = combo_fixture()
        state.tools.update(heating().tools)
        agent = ConversationCoordinator(state)
        for text, target, room, extra in [
                ("Imposta la luce magenta al 20% e spegni il riscaldamento nello studio",
                 DESK, "studio", {"luminosita": 20, "tonalita": 300, "saturazione": 100}),
                ("Accendi la luce e spegni il riscaldamento nello studio Hobby",
                 HOBBY, "studio_hobby", {"action": "on"}),
                ("Luce studio al 20% e spegni il riscaldamento nello studio Hobby",
                 DESK, "studio_hobby", {"luminosita": 20}),
                ("Imposta la luce al 30% e spegni il riscaldamento nello studio",
                 DESK, "studio", {"luminosita": 30}),
                ("Luce studio bianca fredda e spegni il riscaldamento nello studio Hobby",
                 DESK, "studio_hobby", {"kelvin": 6500})]:
            with self.subTest(text=text):
                result = await agent.handle(text, text, "it", dry_run=True)
                self.assertEqual([c.variables for c in result.calls],
                                 [{"target": target, **extra}, {"stanza": room, "action": "off"}])
        state.hass.call_service.assert_not_awaited()

    async def test_preview_cannot_bypass_later_permission_change(self):
        from test_room_heating import heating, CONTROL
        self.state.tools.update(heating().tools)
        command = "Imposta la luce bianca e accendi il riscaldamento nello studio"
        preview = await self.say(command, dry_run=True)
        self.assertEqual(preview.kind, "action")
        del self.state.tools[CONTROL]
        self.assertFalse((await self.say(command)).calls)
        self.state.hass.check_services.assert_not_awaited()
        self.state.hass.call_service.assert_not_awaited()

    async def test_no_shared_room_guesses_or_incomplete_list(self):
        from test_room_heating import heating
        self.state.tools.update(heating().tools)
        for phrase in ("nello studio Hobby", "nello studio Obby", "nello studio e spegni cucina",
                       "", "nello studio domani", "nello studio?", "nello studio o in bagno"):
            text = "Imposta la luce bianca e accendi il riscaldamento " + phrase
            result = await self.say(text, text, dry_run=True)
            self.assertFalse(result.calls)
            self.assertNotIn("Confermi", result.text, text)
            self.assertFalse((await self.say("sì", text, dry_run=True)).calls)
        self.state.hass.call_service.assert_not_awaited()

    async def test_real_preflight_checks_all_without_sending_services(self):
        from hass_api import HomeAssistant, ServiceAvailability
        client = HomeAssistant("test")
        client._registry_command = AsyncMock(return_value=[
            {"entity_id": name, "state": "off"} for name in ("script.first", "script.second", DESK)])
        with self.assertRaisesRegex(ServiceDispatchError, "target-unavailable"):
            await client.check_services([("script.first", ServiceAvailability(required=(DESK,)), {}),
                                         ("script.second", ServiceAvailability(required=(FLOOR,)), {})])
        client._registry_command.assert_awaited_once_with({"type": "get_states"})

    async def test_conjunctions_and_mixed_actions(self):
        for text, expected in [
            (SHARED, (SALONE, KITCHEN)),
            ("Accendi salone, cucina e corridoio.", (SALONE, KITCHEN, CORRIDOR)),
            ("Accendi il salone e poi spegni la piantana", (SALONE, FLOOR)),
            ("Spegni la cucina. Accendi il salone.", (KITCHEN, SALONE)),
            ("Accendi la ventola bagno e spegni il salone", ("switch.ventola_bagno", SALONE)),
            ("Luce studio magenta e spegni la cucina", (DESK, KITCHEN)),
            ("Spegni la cucina e scrivania bianca", (KITCHEN, DESK)),
            ("Luce studio al 20% e corridoio al 10%", (DESK, CORRIDOR)),
            ("Accendi la luce in studio e spegni lo studio Hobby", (DESK, HOBBY)),
        ]:
            with self.subTest(text=text):
                result = await self.say(text, text, dry_run=True)
                self.assertEqual(result.kind, "action", (result.text, result.issues))
                self.assertEqual(result.targets, expected)
        self.state.recognizer.get_tool_calls_with_history.assert_not_called()
        self.state.hass.call_service.assert_not_called()

    async def test_acknowledgment_after_preview_cannot_dispatch(self):
        await self.say(PAIR, dry_run=True)
        for response in ("sì", "confermo", "no", "annulla", "va bene"):
            self.assertFalse((await self.say(response)).calls)
        self.state.hass.call_service.assert_not_awaited()

    async def test_queued_acknowledgment_does_not_dispatch_an_extra_batch(self):
        async with self.coord._session("chat").lock:
            first = asyncio.create_task(self.say(SHARED))
            await asyncio.sleep(0)
            early = asyncio.create_task(self.say("sì"))
            await asyncio.sleep(0)
        self.assertEqual((await first).kind, "accepted")
        self.assertFalse((await early).calls)
        self.assertEqual(self.state.hass.call_service.await_count, 2)

    async def test_incomplete_ambiguous_or_overlapping_abstains_entirely(self):
        for text in ("Accendi studio e poi accendi", "Accendi la cucina e spegni la cucina",
                     "Accendi la luce nella ventola bagno e spegni la cucina",
                     "Accendi il salone e non spegnere la cucina", "Accendi il salone e spegni?",
                     "Accendi il salone e la stanza sconosciuta", "Luce studio verde e blu",
                     "Accendi il corridoio e spegni il led corridoio porta",
                     "Accendi cucina e accendi la luce della cucina",
                     "Accendi il corridoio e accendi i led del corridoio",
                     "Accendi il salone e abbassa l'oscurità",
                     "Luce studio al 20% e spegni scrivania", "Accendi salone e spegni la cucina domani",
                     "Accendi studio e poi spegni la piantana se fa caldo"):
            result = await self.say(text, text)
            self.assertFalse(result.calls, text)
            self.assertNotIn("Confermi", result.text, text)
            self.assertFalse((await self.say("sì", text)).calls, text)
        self.state.hass.call_service.assert_not_awaited()

    async def test_existing_unavailable_second_target_prevents_first_dispatch(self):
        self.state.hass.check_services.side_effect = ServiceDispatchError("target-unavailable")
        result = await self.say("Accendi salone e piantana")
        self.assertEqual(result.kind, "error")
        self.assertIn("target-unavailable", result.issues)
        self.state.hass.call_service.assert_not_awaited()
        recap = await self.say("Qual è il mio ultimo comando?")
        self.assertIn("indisponibile", recap.text.casefold())

    async def test_route_lost_after_first_dispatch_keeps_receipt(self):
        self.coord._same_single_light = AsyncMock(side_effect=[True, False])
        result = await self.say("Accendi il salone e spegni la luce fuori")
        self.assertEqual([x["status"] for x in result.results], ["accepted", "unavailable"])
        self.assertIn("precedenti", result.text)

    async def test_stop_after_partial_failure(self):
        self.state.hass.call_service.side_effect = [None, ServiceDispatchError("service-rejected")]
        result = await self.say("Accendi salone, cucina e corridoio")
        self.assertEqual(result.kind, "error")
        self.assertEqual([x["status"] for x in result.results], ["accepted", "failed"])
        self.assertEqual(self.state.hass.call_service.await_count, 2)
        self.assertIn("precedenti", result.text)

    async def test_single_group_is_one_logical_device(self):
        result = await self.say("Accendi il corridoio")
        self.assertEqual(result.kind, "accepted")
        self.assertEqual(result.targets, (CORRIDOR,))
        self.assertEqual(set(self.state.hass.call_service.await_args.kwargs["availability"].required),
                         {CORRIDOR, *MEMBERS})

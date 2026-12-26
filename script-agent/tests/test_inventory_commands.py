"""Speech follows only verified lists and pinned room scripts. No network access."""
import unittest
from unittest.mock import AsyncMock

from conversation import ConversationCoordinator
from home_extras import LED_ENTITY
from models import Entity
from named_devices import _MAIN_LIGHTS, _CORRIDOR_GROUP, _CORRIDOR_MEMBERS, _STUDIO_LIGHT
from room_heating import CONTROL, ROOMS
from test_room_heating import heating
from test_light_levels import fixture
from test_named_devices import KITCHEN, VERANDA, SALONE

OTHER = next(rule[3] for alias, rule in _MAIN_LIGHTS.items() if alias.startswith("studio "))
LIGHTS = "Che luci sono accese?"
RADIATORS = "Che termosifoni sono accesi?"


class InventoryTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.state = fixture()
        self.state.tools.update(heating().tools)
        self.info = self.state.hass_info
        self.exposed = {}
        self.states = {}
        for key in {_STUDIO_LIGHT, OTHER, KITCHEN, VERANDA, SALONE, _CORRIDOR_GROUP}:
            self.add(key, "off")
        self.states[_CORRIDOR_GROUP]["attributes"] = {"entity_id": sorted(_CORRIDOR_MEMBERS)}
        for area in ("studio", "bagno"):
            key = "climate." + area
            self.info.entities[key] = Entity(key, "Radiator " + area, area_id=area)
            self.add(key, "heat", hvac_action="heating" if area == "studio" else "idle",
                     hvac_modes=["heat", "off"])
        self.hass = self.state.hass
        self.hass.check_services = AsyncMock()
        self.hass.call_service = AsyncMock(side_effect=self.apply)
        self.hass._registry_command = AsyncMock(side_effect=self.read)
        self.agent = ConversationCoordinator(self.state)

    def add(self, key, mode, **attrs):
        self.exposed[key] = {"conversation": True}
        self.states[key] = {"entity_id": key, "state": mode, "attributes": attrs}

    async def read(self, command):
        if command["type"] == "homeassistant/expose_entity/list":
            return {"exposed_entities": self.exposed}
        if command["type"] == "get_states":
            return list(self.states.values())
        raise AssertionError(command)

    async def apply(self, domain, service, **args):
        self.assertEqual((domain, service), ("script", "turn_on"))
        variables = args["service_data"]["variables"]
        if "stanza" in variables:
            self.add("input_boolean.controllo_temperatura_" + variables["stanza"], variables["action"])
        else:
            self.states[variables["target"]]["state"] = variables["action"]

    async def say(self, text, session="test", lang="it-IT", **kw):
        return await self.agent.handle(session, text, lang, **kw)

    async def test_one_turn_and_only_original_devices(self):
        self.add(_STUDIO_LIGHT, "on")
        self.add(KITCHEN, "on")
        self.add(OTHER, "unavailable")
        reply = await self.say(LIGHTS)
        self.assertTrue(reply._listen_for_followup)
        self.assertFalse(reply.targets)
        self.add(OTHER, "on")
        self.add(SALONE, "on")
        result = await self.say("Spegnile tutte.", turn_id="one")
        self.assertEqual(set(result.targets), {_STUDIO_LIGHT, KITCHEN}, result.text)
        self.assertEqual(result.kind, "accepted", result.issues)
        self.assertFalse(getattr(result, "_listen_for_followup", False))
        self.assertIs(await self.say("Spegnile tutte.", turn_id="one"), result)
        self.assertFalse((await self.say("Spegnile tutte")).calls)
        self.assertEqual(self.hass.call_service.await_count, 2)
        self.assertEqual(self.states[OTHER]["state"], "on")

    async def test_only_study_and_never_its_namesake(self):
        self.add(_STUDIO_LIGHT, "on")
        self.add(OTHER, "on")
        await self.say(LIGHTS)
        reply = await self.say("Spegni solo quella dello studio")
        self.assertEqual(reply.targets, (_STUDIO_LIGHT,), reply.text)
        self.assertEqual(self.states[OTHER]["state"], "on")
        await self.say(LIGHTS)
        self.assertFalse((await self.say("Spegni solo quella dello studio")).calls)

    async def test_reference_denials(self):
        self.add(_STUDIO_LIGHT, "on")
        for text in ("Spegnili tutti", "Spegnile tutte tranne lo studio", "Spegni quella del bagno",
                     "Spegni solo quella dello studio e cucina", "Spegnile tutte?"):
            await self.say(LIGHTS)
            self.assertFalse((await self.say(text)).calls, text)
        await self.say(LIGHTS)
        self.assertFalse((await self.say("spegnile tutte", session="other")).calls)
        self.assertFalse((await self.say("spegnile tutte", dry_run=True)).calls)
        await self.say(LIGHTS)
        self.state.configuration_revision += 1
        self.assertFalse((await self.say("spegnile tutte")).calls)
        await self.say(LIGHTS)
        now = self.agent.store.clock()
        self.agent.store.clock = lambda: now + 61
        self.assertFalse((await self.say("spegnile tutte")).calls)
        self.hass.call_service.assert_not_awaited()

    async def test_current_exposure_and_members_must_match(self):
        self.add(_STUDIO_LIGHT, "on")
        await self.say(LIGHTS)
        self.exposed[_STUDIO_LIGHT]["conversation"] = False
        self.assertFalse((await self.say("spegnile tutte")).calls)
        self.states[_CORRIDOR_GROUP]["state"] = "on"
        await self.say(LIGHTS)
        self.states[_CORRIDOR_GROUP]["attributes"]["entity_id"].append("light.another")
        self.assertFalse((await self.say("spegnile tutte")).calls)
        self.hass.call_service.assert_not_awaited()

    async def test_no_listen_on_empty_or_unknown_and_no_ambiguous_singular(self):
        self.add(KITCHEN, "unavailable")
        self.assertFalse(getattr(await self.say(LIGHTS), "_listen_for_followup", False))
        self.add(KITCHEN, "on")
        self.add(VERANDA, "on")
        await self.say(LIGHTS)
        self.assertFalse((await self.say("Spegni solo quella in cucina")).calls)
        self.hass.call_service.assert_not_awaited()

    async def test_radiators_and_heating_subset(self):
        for question, reply, targets in (
                (RADIATORS, "Spegnili tutti", {"studio", "bagno"}),
                (RADIATORS, "Spegni solo quello dello studio", {"studio"}),
                ("Quali termosifoni stanno scaldando?", "Spegnili tutti", {"studio"})):
            await self.say(question)
            result = await self.say(reply)
            self.assertEqual(set(result.targets), targets, result.text)
            self.assertEqual(result.kind, "accepted", result.issues)
            self.assertTrue(all(c.tool_id == CONTROL and c.variables["action"] == "off" for c in result.calls))

    async def test_all_direct_lights_and_only_room_controllers(self):
        self.add(KITCHEN, "on")
        self.add(_STUDIO_LIGHT, "on")
        self.add(OTHER, "unavailable")
        self.add("switch.relay", "on")
        for text, expected in (("spegni tutte le luci", {_STUDIO_LIGHT, KITCHEN}),
                               ("spegni tutto", ROOMS | {_STUDIO_LIGHT, KITCHEN})):
            plan = await self.say(text, dry_run=True)
            self.assertEqual(set(plan.targets), expected, plan.text)
            self.assertTrue(all(call.variables["action"] == "off" for call in plan.calls))
            self.assertIn("verificare", plan.text)
        self.hass.call_service.assert_not_awaited()

    async def test_every_pinned_light_including_group_and_led(self):
        self.info.entities[LED_ENTITY] = Entity(LED_ENTITY, "LED cucina", area_id="cucina")
        expected = {rule[3] for rule in _MAIN_LIGHTS.values()} | {LED_ENTITY}
        for target in expected:
            if target == _CORRIDOR_GROUP:
                self.states[target]["state"] = "on"
            else:
                self.add(target, "on")
        plan = await self.say("Spegni tutte le luci.", dry_run=True)
        self.assertEqual(set(plan.targets), expected, plan.text)
        self.assertEqual(len(plan.calls), len(expected))
        self.hass.call_service.assert_not_awaited()

    async def test_spoken_radiator_pairs_use_only_two_controllers(self):
        from hass_api import SatelliteInfo
        mic = SatelliteInfo(entity_id="assist_satellite.study", area_id="studio")
        for text in (
            "Accendi i termosifoni di studio e corridoio.",
            "Accendi i termosifoni dello studio e del corridoio",
            "Accendi i termo sifoni di studio e corridoio",
            "Accendi il scaldamento in studio e corridoio.",
            "Accendi il ri scaldamento in studio e in corridoio.",
            "Accendi i termosifoni di studio e corridoi.",
            "Accendi i termosifoni, di studio e corridoio",
            "Accendi i termosifoni di studio ed il corridoio.",
            "Accendi i termosifoni di studio, e corridoio.",
            "Accendi i termosifoni di studio e corridoio!",
            "Spegni i termo-sifoni dello studio e del corridoio",
        ):
            with self.subTest(text=text):
                plan = await self.say(text, session=text, satellite=mic, dry_run=True)
                self.assertEqual(plan.targets, ("studio", "corridoio"), (plan.text, plan.issues))
                self.assertEqual([(c.tool_id, c.variables["action"]) for c in plan.calls],
                                 [(CONTROL, "off" if text.startswith("Spegni") else "on")] * 2)
        self.hass.call_service.assert_not_awaited()

    async def test_spoken_radiator_pair_never_guesses_an_action_or_another_area(self):
        from models import Area
        for text in (
            "Non accendere i termosifoni di studio e corridoio",
            "Accenni i termosifoni di studio e corridoio.",
            "Accendi i termosifoni di studio e corridoio?",
            "Accendi i termosifoni di studio e corridoio tranne lo studio.",
            "Accendi i termo sifoni di studio e cucina.",
            "Accendi i termosifoni di studio o corridoio",
            "Accendi i termosifoni di studio e corridoi e corridoio.",
            "Accendi i termosifoni di studio e corridoi laterali.",
        ):
            with self.subTest(text=text):
                self.assertFalse((await self.say(text, session=text, dry_run=True)).calls)
        self.info.areas["other_hall"] = Area("other_hall", "Corridoi")
        denied = await self.say("Accendi i termosifoni di studio e corridoi", dry_run=True)
        self.assertFalse(denied.calls)
        self.hass.call_service.assert_not_awaited()


    async def test_singular_radiator_with_two_rooms_from_speech(self):
        from hass_api import SatelliteInfo
        mic = SatelliteInfo(entity_id="assist_satellite.other", area_id="bagno")
        self.state.geometry.entity_areas.update({"climate.desk": "studio", "climate.hall": "corridoio"})
        for text, action in (
                ("accendi il termosifone di studio e corridoio.", "on"),
                ("Spegni il termosifone dello studio e del corridoio", "off"),
                ("Accendi termosifone studio e corridoio", "on"),
                ("Accendi il termo sifone di studio e corridoio", "on")):
            with self.subTest(text=text):
                plan = await self.say(text, session=text, satellite=mic, dry_run=True)
                self.assertEqual(plan.targets, ("studio", "corridoio"), plan.text)
                self.assertEqual([(c.tool_id, c.variables["action"], c.variables["stanza"]) for c in plan.calls],
                                 [(CONTROL, action, "studio"), (CONTROL, action, "corridoio")])
        self.hass.call_service.assert_not_awaited()

    async def test_singular_requires_one_radiator_per_named_room_before_any_dispatch(self):
        phrase = "accendi il termosifone di studio e corridoio."
        rooms = self.state.geometry.entity_areas
        rooms["climate.desk"] = "studio"
        self.assertFalse((await self.say(phrase)).calls)
        rooms.update({"climate.hall": "corridoio", "climate.other_hall": "corridoio"})
        self.assertFalse((await self.say(phrase)).calls)
        del rooms["climate.other_hall"]
        for text in ("Accendi il termosifone di studio e cucina", "Accendi il termosifone ovunque",
                     "Accendi il termosifone di studio e corridoio?",
                     "Accendi il termosifone di studio e la luce del corridoio"):
            self.assertFalse((await self.say(text, session=text)).calls, text)
        self.hass.check_services.assert_not_awaited()
        self.hass.call_service.assert_not_awaited()


    async def test_all_and_named_room_controls(self):
        for text, expected, action in (
                ("Spegni tutti i termosifoni", ROOMS, "off"),
                ("Spegni il riscaldamento", ROOMS, "off"),
                ("Accendi il riscaldamento ovunque", ROOMS, "on"),
                ("Accendi il riscaldamento in tutte le stanze.", ROOMS, "on"),
                ("Accendi il riscaldamento in studio, camera, salone e corridoio",
                 {"studio", "camera_da_letto", "soggiorno", "corridoio"}, "on"),
                ("Spegni il riscaldamento in studio e salone", {"studio", "soggiorno"}, "off")):
            plan = await self.say(text, dry_run=True)
            self.assertEqual(set(plan.targets), expected, (text, plan.text))
            self.assertEqual(len(plan.calls), len(expected))
            for call in plan.calls:
                self.assertEqual(call.tool_id, CONTROL)
                self.assertEqual(call.variables, {"stanza": call.variables["stanza"], "action": action})
        self.hass.call_service.assert_not_awaited()

    async def test_invalid_or_partial_lists_never_dispatch(self):
        for text in ("Accendi il riscaldamento in studio, cucina e salone",
                     "Accendi il riscaldamento in studio e studio",
                     "Accendi il riscaldamento ovunque tranne in studio",
                     "Spegni tutto tranne la cucina", "Spegni tutte le luci?", "Spegni tutto?",
                     "Spegni il riscaldamento in studio, bagno e giardino"):
            self.assertFalse((await self.say(text)).calls, text)
        self.hass.call_service.assert_not_awaited()

    async def test_esp32_origin_and_controller_dispatch(self):
        from hass_api import SatelliteInfo
        mic = SatelliteInfo(entity_id="assist_satellite.study", area_id="studio")
        other = SatelliteInfo(entity_id="assist_satellite.other", area_id="bagno")
        await self.say(RADIATORS, satellite=mic)
        self.assertFalse((await self.say("Spegnili tutti", satellite=other)).calls)
        result = await self.say("Spegni solo quello dello studio", satellite=mic)
        self.assertEqual(result.targets, ("studio",), result.text)
        self.assertEqual(result.calls[0].variables["satellite"]["entity_id"], mic.entity_id)
        result = await self.say("Accendi il riscaldamento in studio camera salone e corridoio", satellite=mic)
        self.assertEqual(result.targets, ("studio", "camera_da_letto", "soggiorno", "corridoio"), result.text)
        self.assertEqual(result.kind, "accepted")
        self.assertIn("controllo del riscaldamento", result.text)
        self.assertEqual(self.hass.call_service.await_count, 5)

    async def test_preflight_failure_and_changed_states(self):
        self.add(_STUDIO_LIGHT, "on")
        self.add(KITCHEN, "on")
        await self.say(LIGHTS)
        self.add(KITCHEN, "off")
        self.assertFalse((await self.say("Spegnile tutte")).calls)
        self.hass.check_services.side_effect = TimeoutError()
        result = await self.say("Spegni tutto")
        self.assertEqual(result.kind, "error")
        self.hass.call_service.assert_not_awaited()

    async def test_english_list(self):
        self.add(_STUDIO_LIGHT, "on")
        await self.say("Which lights are on?", lang="en")
        reply = await self.say("Turn off only the one in the study", lang="en")
        self.assertEqual(reply.targets, (_STUDIO_LIGHT,), reply.text)
        plan = await self.say("Turn on heating in the study, bedroom and living room", lang="en", dry_run=True)
        self.assertEqual(set(plan.targets), {"studio", "camera_da_letto", "soggiorno"}, plan.text)

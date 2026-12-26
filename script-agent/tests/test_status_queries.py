"""Status reports never dispatch a script or expand the Assist catalog."""
import unittest
from unittest.mock import AsyncMock

from conversation import ConversationCoordinator
from home_extras import LED_ENTITY, recognize_home_extra
from models import Area, Entity
from test_room_lights import setup_verified_lights


class StatusTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.state = setup_verified_lights()
        self.state.hass_info.entities = {}
        self.exposed = {}
        self.states = []
        self.state.hass.call_service = AsyncMock()

        async def read(command):
            if command == {"type": "homeassistant/expose_entity/list"}:
                return {"exposed_entities": self.exposed}
            if command == {"type": "get_states"}:
                return self.states
            raise AssertionError(command)

        self.state.hass._registry_command = AsyncMock(side_effect=read)
        self.agent = ConversationCoordinator(self.state)

    def add(self, key, label, value, area=None, **attrs):
        info = self.state.hass_info
        if area:
            info.areas[area] = Area(area, area.title())
        self.exposed[key] = {"conversation": True}
        info.entities[key] = Entity(key, label, attributes=attrs, area_id=area)
        self.states.append(dict(entity_id=key, state=value, attributes=attrs))

    async def ask(self, text, language="it-IT", dry_run=False):
        plan = await self.agent.handle("test", text, language, dry_run=dry_run)
        self.assertEqual((plan.kind, plan.source), ("reply", "home-extra"))
        self.assertFalse(plan.calls)
        self.state.hass.call_service.assert_not_awaited()
        return plan.text

    async def test_only_exposed_group_once_including_led_switch(self):
        self.add("light.group", "Hall", "on", entity_id=["light.child"])
        self.add("light.child", "Strip", "on")
        self.add("light.study", "abc", "on", "studio")
        self.add(LED_ENTITY, "LED", "on")
        self.add("light.hidden", "Invisible", "on")
        self.exposed["light.hidden"]["conversation"] = False
        self.add("switch.relay", "Relay", "on")
        self.add("light.desk", "Desk", "unavailable")
        for text, lang in [("Che luci sono accese?", "it"), ("Which lights are on?", "en-US")]:
            answer = await self.ask(text, lang)
            self.assertEqual(answer.count("Hall"), 1)
            for name in ("Studio", "LED", "Desk"):
                self.assertIn(name, answer)
            for name in ("Invisible", "Relay", "Strip"):
                self.assertNotIn(name, answer)

    async def test_freshness_all_off_empty_unavailable_and_failure(self):
        self.add("light.a", "Desk", "off")
        self.assertIn("spente", await self.ask("Quali luci sono accese ora?"))
        self.states[0]["state"] = "on"
        self.assertIn("Desk", await self.ask("Che luci sono accese?"))
        self.states.clear()
        self.assertIn("verificare", await self.ask("Che luci sono accese?"))
        self.exposed.clear()
        self.assertIn("esposti", await self.ask("Che luci sono accese?"))
        self.state.hass._registry_command.side_effect = TimeoutError()
        self.assertIn("Non riesco", await self.ask("Che luci sono accese?"))

    async def test_radiators_and_idle_and_no_inferred_heat(self):
        for area, mode, action in [("study", "heat", "heating"), ("bedroom", "heat", "idle"),
                                   ("hall", "off", "off"), ("garage", "heat", None),
                                   ("loft", "unavailable", None)]:
            self.add("climate." + area, area, mode, area, hvac_modes=["heat","off"], hvac_action=action)
        self.add("climate.ac", "Air", "heat", "bath", hvac_modes=["heat", "cool", "off"])
        for text, lang in [("Che termosifoni sono accesi?", "it"), ("Which radiators are on?", "en")]:
            answer = await self.ask(text, lang)
            for area in ("Study", "Bedroom", "Garage", "Loft"):
                self.assertIn(area, answer)
            self.assertNotIn("Hall", answer)
            self.assertNotIn("Bath", answer)
        answer = await self.ask("Quali termosifoni stanno scaldando?")
        self.assertIn("Study", answer)
        self.assertNotIn("Bedroom", answer)

    async def test_preview_and_no_partial_matches(self):
        self.add("climate.studio", "Valve", "off", "studio", hvac_modes=["heat","off"])
        self.assertIn("Simulazione", await self.ask("Che termosifoni sono accesi?", dry_run=True))
        self.state.hass._registry_command.assert_not_awaited()
        self.assertIn("spenti", await self.ask("Che termosifoni sono accesi?"))
        self.assertIsNone(recognize_home_extra("Che luci sono accese e spegni tutto", "it"))
        self.assertIsNone(recognize_home_extra("Which lights are on in the garage?", "en"))

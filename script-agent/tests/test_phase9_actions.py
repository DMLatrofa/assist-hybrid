"""Phase 9 integration through the coordinator without Home Assistant writes."""
import unittest
from unittest.mock import AsyncMock

from command_batch import _matches
from conversation import ConversationCoordinator, _safe_reading
from home_extras import LED_ENTITY, SHOPPING_ENTITY
from hass_api import HomeAssistant
from models import Area, Entity
from test_light_levels import fixture, DESK, HOBBY
from test_named_devices import KITCHEN, SALONE
from tool_mapping import MappedCall


class PhaseNine(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.state = fixture()
        info = self.state.hass_info
        for id_, name, area in ((LED_ENTITY, "LED cucina", "cucina"),
                                (SHOPPING_ENTITY, "Lista della spesa", None),
                                ("sensor.termostato_camera_da_letto_temperature", "Termometro", "camera_da_letto")):
            info.entities[id_] = Entity(id_, name, area_id=area)
            if area:
                info.areas[area] = Area(area, area.replace("_", " "))
        self.state.hass.check_services = AsyncMock()
        self.coord = ConversationCoordinator(self.state)

    async def say(self, text, **kw):
        return await self.coord.handle("turns", text, "it", **kw)

    async def test_room_choices_return_only_the_explicit_bulb(self):
        result = await self.say("Spegni la luce in studio, Obby.", dry_run=True)
        self.assertIn("seconda stanza", result.text)
        result = await self.say("la seconda stanza", dry_run=True)
        self.assertEqual(result.targets, (HOBBY,))

    async def test_readback_distinguishes_zero_from_minimum_brightness(self):
        call = MappedCall("lightlevel", {"luminosita": 0})
        self.assertTrue(_matches({DESK: {"state": "off"}}, DESK, call))
        self.assertFalse(_matches({DESK: {"state": "on", "attributes": {"brightness": 1}}}, DESK, call))

    async def test_confirmed_states_and_unobserved_results_have_different_replies(self):
        self.state.hass._registry_command = AsyncMock(return_value=[
            {"entity_id": SALONE, "state": "on"}, {"entity_id": KITCHEN, "state": "off"}])
        result = await self.say("Accendi salone e spegni cucina")
        self.assertIn("Ho acceso", result.text)
        self.assertIn("spento", result.text)
        self.state.hass._registry_command.side_effect = TimeoutError()
        result = await self.say("Accendi salone e spegni cucina")
        self.assertIn("non verificato", result.text)
        self.assertEqual(self.state.hass.call_service.await_count, 4)

    async def test_shopping_is_local_including_bad_punctuation(self):
        for phrase in ("Aggiungi il latte alla lista della, spesa",
                       "Metti latte nella lista della spesa e spegni lo studio",
                       "Aggiungi il latte alla lista della spesa"):
            self.assertFalse(_safe_reading(self.state, phrase, "it"))
            result = await self.say(phrase, dry_run=True)
            self.assertEqual(result.source, "home-extra")
            self.assertFalse(result.calls)
        self.assertEqual(result.targets, (SHOPPING_ENTITY,))
        self.assertNotIn("latte", str(self.coord._session("turns").history))
        self.state.recognizer.get_tool_calls_with_history.assert_not_called()
        self.state.hass.call_service.assert_not_awaited()

    async def test_extra_preview_and_revoked_kitchen_led_stop_everything(self):
        for phrase, target in (("Spegni i led della cucina", LED_ENTITY),
                               ("Mi dici quanti gradi ci sono in camera da letto?",
                                "sensor.termostato_camera_da_letto_temperature")):
            plan = await self.say(phrase, dry_run=True)
            self.assertEqual(plan.targets, (target,), plan.text)
        hass = self.state.hass = HomeAssistant("fake")
        hass.call_service = AsyncMock()
        text = "Accendi il salone e spegni il LED cucina"
        preview = await self.say(text, dry_run=True)
        self.assertEqual(preview.targets, (SALONE, LED_ENTITY), preview.text)
        for attrs, state in (({"entity_id": ["switch.other"]}, "on"), ({}, "jammed")):
            hass._registry_command = AsyncMock(side_effect=[
                {"exposed_entities": {LED_ENTITY: {"conversation": True}}},
                [{"entity_id": preview.calls[0].script_id, "state": "off"},
                 {"entity_id": SALONE, "state": "off"},
                 {"entity_id": LED_ENTITY, "state": state, "attributes": attrs}]])
            result = await self.say(text)
            self.assertEqual(result.kind, "error")
            self.assertFalse(result.results, result.text)
            hass.call_service.assert_not_awaited()

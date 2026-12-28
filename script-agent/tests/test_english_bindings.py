"""English command phrasing keeps the catalog bindings of the original request."""

import unittest

from action_validation import index_assist
from conversation import ConversationCoordinator
from models import Entity
from test_light_levels import HOBBY
from test_named_devices import DESK, VERANDA
from test_room_lights import configure
from test_verified_phrasing import catalog


class EnglishBindingTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.state = catalog()
        self.agent = ConversationCoordinator(self.state)

    def add_collision(self, name):
        info = self.state.hass_info
        key = "switch.duplicate"
        info.catalog_entities[key] = Entity(key, name, area_id="cucina")
        self.state.set_home_info(info)
        index_assist(self.state)

    async def preview(self, text, lang="en"):
        return await self.agent.handle(text, text, lang, dry_run=True)

    async def test_temperature_uses_the_spoken_device_noun(self):
        self.add_collision("Study heating")
        heating = "Set the study heating to 22 degrees."
        result = await self.agent.handle(heating, heating, "en")
        self.assertNotIn(result.kind, ("action", "accepted"))
        result = await self.preview("Set the study thermostat to 22 degrees.")
        self.assertEqual((result.kind, result.targets), ("action", ("studio",)), result.issues)
        self.assertEqual(result.calls[0].variables["temperatura"], 22)
        self.state.hass.call_service.assert_not_called()

    async def test_shared_plural_noun_still_checks_the_catalog(self):
        text = "Turn off the study and second study lights."
        result = await self.preview(text)
        self.assertEqual((result.kind, result.targets), ("action", (DESK, HOBBY)), result.issues)
        self.add_collision("Second study lights")
        result = await self.agent.handle(text, text, "en")
        self.assertNotIn(result.kind, ("action", "accepted"))
        self.state.hass.call_service.assert_not_called()

    async def test_ordinal_room_alias_survives_an_unrelated_custom_shortcut(self):
        configure(self.state, "cucina", VERANDA, ["ristoro"])
        index_assist(self.state)
        for text, lang in (("Switch off the light in the second study.", "en"),
                           ("Spegni la luce del secondo studio.", "it")):
            with self.subTest(text=text):
                result = await self.preview(text, lang)
                self.assertEqual((result.kind, result.targets), ("action", (HOBBY,)), result.issues)

        self.add_collision("Study")
        text = "Switch off the light in the second study."
        result = await self.agent.handle(text, text, "en")
        self.assertNotIn(result.kind, ("action", "accepted"))
        self.state.hass.call_service.assert_not_called()

    async def test_locative_settings_require_a_percentage_for_dim(self):
        for verb in ("Set", "Dim"):
            with self.subTest(verb=verb):
                result = await self.preview(f"{verb} the light in the second study to 30%.")
                self.assertEqual((result.kind, result.targets), ("action", (HOBBY,)), result.issues)
                self.assertEqual(result.calls[0].variables["luminosita"], 30)
        for setting in ("blue", "blue at 30%", "full brightness"):
            with self.subTest(setting=setting):
                text = f"Dim the light in the study to {setting}."
                result = await self.agent.handle(text, text, "en")
                self.assertNotIn(result.kind, ("action", "accepted"))
        self.state.hass.call_service.assert_not_called()

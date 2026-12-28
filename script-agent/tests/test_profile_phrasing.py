import tempfile
import unittest

import automatic_home
import home_profile
from conversation import ConversationCoordinator
from models import Entity
from test_automatic_home import example


class ProfilePhrasingTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.state = example(tmp.name)
        self.agent = ConversationCoordinator(self.state)
        self.call = self.state.hass.call_service

    async def test_one_switch_for_light_and_heat_in_one_area(self):
        for text, language, targets in (
            ("Accendi luce e riscaldamento in studio", "it", ("light.desk", "climate.red")),
            ("Turn off the heating and the light in the office", "en", ("climate.red", "light.desk")),
        ):
            with self.subTest(text=text):
                plan = await self.agent.plan("test", text, language)
                self.assertEqual(plan.targets, targets)
        self.call.assert_not_awaited()

    async def test_dim_does_not_change_color_or_select_maximum(self):
        for value in ("blue", "full brightness", "blue at 30 percent"):
            text = f"Dim the office light to {value}."
            plan = await self.agent.handle(text, text, "en")
            self.assertNotIn(plan.kind, ("action", "accepted"))
            self.call.assert_not_awaited()

    async def test_named_controls_and_settings(self):
        for language, phrase, target, service, data in (
            ("it", "Mi spegni la luce nello studio?", "light.desk", "light.turn_off", {}),
            ("en", "Could you turn the office light off?", "light.desk", "light.turn_off", {}),
            ("it", "Metti la luce blu in studio.", "light.desk", "light.turn_on", {"hs_color": [240, 100]}),
            ("en", "Set the office light to warm white at 65 percent.", "light.desk", "light.turn_on",
             {"color_temp_kelvin": 2700, "brightness_pct": 65}),
            ("it", "In studio voglio la luce bianca calda al 65 per cento.", "light.desk", "light.turn_on",
             {"color_temp_kelvin": 2700, "brightness_pct": 65}),
            ("en", "Dim the office light to 35 percent.", "light.desk", "light.turn_on", {"brightness_pct": 35}),
            ("it", "Luce del corridoio al massimo.", "light.lamp", "light.turn_on", {"brightness_pct": 100}),
            ("en", "Set the hall light to one percent.", "light.lamp", "light.turn_on", {"brightness_pct": 1}),
            ("it", "Imposta il termostato dello studio a 21 gradi e mezzo.", "climate.red", "climate.set_temperature",
             {"temperature": 21.5}),
            ("en", "Set the office thermostat to 21 and a half degrees.", "climate.red", "climate.set_temperature",
             {"temperature": 21.5}),
            ("en", "Turn off the office radiator.", "climate.red", "climate.set_hvac_mode", {"hvac_mode": "off"}),
        ):
            with self.subTest(phrase=phrase):
                plan = await self.agent.plan("test", phrase, language)
                self.assertEqual(plan.kind, "action")
                self.assertEqual(plan.preview, [{"target": target, "service": service, "data": data}])
        self.call.assert_not_awaited()

    async def test_compounds_keep_order_and_share_only_explicit_control(self):
        for language, phrase, targets, services in (
            ("it", "Imposta il termostato dello studio a 22 gradi e poi spegni la luce del corridoio.",
             ("climate.red", "light.lamp"), ("climate.set_temperature", "light.turn_off")),
            ("en", "First switch the hall light off, then turn on the heating in the office.",
             ("light.lamp", "climate.red"), ("light.turn_off", "climate.set_hvac_mode")),
            ("en", "Could you switch the hall light off, then turn on the heating in the office?",
             ("light.lamp", "climate.red"), ("light.turn_off", "climate.set_hvac_mode")),
            ("en", "Turn off the office and hall lights.",
             ("light.desk", "light.lamp"), ("light.turn_off", "light.turn_off")),
            ("it", "Accendi i termosifoni di corridoio e studio.",
             ("climate.blue", "climate.red"), ("climate.set_hvac_mode", "climate.set_hvac_mode")),
            ("en", "Turn the light off in the hall, then in the office.",
             ("light.lamp", "light.desk"), ("light.turn_off", "light.turn_off")),
            ("it", "Imposta la luce bianca e accendi il riscaldamento nello studio.",
             ("light.desk", "climate.red"), ("light.turn_on", "climate.set_hvac_mode")),
            ("en", "Set the light to white and turn on the heating in the office.",
             ("light.desk", "climate.red"), ("light.turn_on", "climate.set_hvac_mode")),
        ):
            with self.subTest(phrase=phrase):
                plan = await self.agent.plan("test", phrase, language)
                self.assertEqual(plan.targets, targets)
                self.assertEqual(tuple(p["service"] for p in plan.preview), services)
        self.call.assert_not_awaited()

    async def test_reads_and_unresolved_compounds_never_dispatch(self):
        info = self.state.hass_info
        info.states["light.desk"].state = "on"
        info.states["climate.red"].state = "heat"
        for language, phrase, label in (
            ("en", "What's the temperature at the office?", "office temperature"),
            ("it", "Quali luci sono ancora accese?", "desk lamp"),
            ("en", "Which rooms have the heating on?", "office radiator"),
        ):
            with self.subTest(phrase=phrase):
                plan = await self.agent.handle(phrase, phrase, language)
                self.assertEqual(plan.kind, "reply")
                self.assertIn(label, plan.text.casefold())
        for language, phrase in (
            ("it", "Spegni la luce dello studio e poi dimmi la temperatura in corridoio."),
            ("en", "Turn off the office light and turn on the hall fan."),
            ("en", "Turn off the office light, then turn off the office light."),
            ("en", "Turn off the office light, then in the spare room."),
            ("en", "Turn off the office light, except the office light."),
            ("en", "Can you turn off the office light or maybe the hall light?"),
            ("en", "Turn off the office light?"),
            ("en", "Turn on the office light to 25% and the hall light."),
            ("en", "Set the office light to 0%."),
            ("it", "Imposta la luce bianca e accendi il riscaldamento dello studio."),
        ):
            with self.subTest(phrase=phrase):
                plan = await self.agent.handle(phrase, phrase, language)
                self.assertEqual(plan.kind, "clarify")
                self.assertFalse(plan.targets)
        self.call.assert_not_awaited()

    async def test_shared_location_must_resolve_to_the_same_area(self):
        info = self.state.hass_info
        permitted = home_profile.catalog(info)
        rules = {key: dict(pin=automatic_home.pin(permitted[key]), aliases=["alcove"], exclude=False, primary=False)
                 for key in ("climate.red", "light.lamp")}
        self.state.home_profile = automatic_home.build(info, rules)
        plan = await self.agent.handle("test", "Set the light to white and turn on heating in the alcove.", "en")
        self.assertEqual(plan.kind, "clarify")
        self.call.assert_not_awaited()

    async def test_ambiguous_names_and_unavailable_features_block_all_actions(self):
        info = self.state.hass_info
        info.entities["light.lamp"] = Entity("light.lamp", "The office light", area_id="second")
        self.state.home_profile = automatic_home.build(info, {})
        plan = await self.agent.handle("test", "Turn off the office light.", "en")
        self.assertEqual(plan.kind, "clarify")
        info.states["light.lamp"].attributes["supported_color_modes"] = ["onoff"]
        self.state.home_profile = automatic_home.build(info, {})
        plan = await self.agent.handle("test", "Turn off the desk lamp, then set the hall light to red.", "en")
        self.assertEqual(plan.kind, "clarify")
        self.call.assert_not_awaited()

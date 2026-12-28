import unittest
from types import SimpleNamespace

from home_extras import execute_home_extra, recognize_home_extra
from models import Area
from overrides import NameOverrides
from script_bindings import BINDINGS, SECOND
from test_home_extras import home_with


class ReadPhrasingTests(unittest.TestCase):
    def test_exact_sensor_questions(self):
        for language, text, target in (
            ("it", "Mi dici che temperatura c’è in salone?", "termometro_salone_temperature"),
            ("it", "A quanto sta l’umidità nel secondo studio?", BINDINGS["second_sensor"] + "_humidity"),
            ("it", "Controlla l’umidità in bagno, per favore.", "termometro_bagno_humidity"),
            ("en", "Could you please tell me the temperature in the living room?", "termometro_salone_temperature"),
            ("en", "What’s the humidity in the second study?", BINDINGS["second_sensor"] + "_humidity"),
            ("en", "Check the humidity in the bathroom.", "termometro_bagno_humidity"),
        ):
            with self.subTest(text=text):
                request = recognize_home_extra(text, language)
                self.assertEqual((request.kind, request.target), ("sensor", "sensor." + target))

    def test_configured_area_aliases_must_be_unique(self):
        second = SECOND.replace(" ", "_")
        aliases = NameOverrides()
        aliases.set_names("area", second, ["Workshop"])
        areas = {second: Area(second, SECOND), "garage": Area("garage", "Garage")}
        state = SimpleNamespace(hass_info=SimpleNamespace(areas=areas), overrides=SimpleNamespace(names=aliases))
        question = "Could you check the humidity in the workshop?"
        request = recognize_home_extra(question, "en", state)
        self.assertEqual(request.target, "sensor." + BINDINGS["second_sensor"] + "_humidity")
        areas["garage"] = Area("garage", "Workshop")
        self.assertEqual(recognize_home_extra(question, "en", state).kind, "unsupported")

    def test_unbound_sensor_room_remains_unsupported(self):
        for text, language in (
            ("Quanti gradi ci sono in veranda?", "it"),
            ("What's the temperature on the veranda?", "en"),
        ):
            with self.subTest(text=text):
                request = recognize_home_extra(text, language)
                self.assertEqual((request.kind, request.target), ("unsupported", ""))

    def test_inventory_preserves_enabled_and_active_modes(self):
        for language, text, kind in (
            ("it", "Quali luci sono ancora accese?", "lights"),
            ("it", "Puoi dirmi in quali stanze è acceso il riscaldamento, per favore?", "radiators"),
            ("it", "Quali termosifoni stanno ancora scaldando?", "heating"),
            ("en", "Which lights are still on?", "lights"),
            ("en", "Could you tell me which rooms have the heating on right now, please?", "radiators"),
            ("en", "Which radiators are still heating?", "heating"),
        ):
            with self.subTest(text=text):
                request = recognize_home_extra(text, language)
                self.assertEqual((request.kind, request.value), ("status", f"{language}/{kind}"))

    def test_combined_read_and_write_is_not_consumed_as_a_single_extra(self):
        for text, lang in (
            ("Dimmi che temperatura c’è in bagno, poi spegni la luce.", "it"),
            ("Controlla l’umidità in bagno e spegni la ventola.", "it"),
            ("Controlla l’umidità in bagno mentre spegni la ventola.", "it"),
            ("Check the humidity in the bathroom and turn the fan off.", "en"),
            ("Check the humidity in the bathroom after you turn the fan off.", "en"),
            ("Turn the bathroom fan off first, then check the humidity in the bathroom.", "en"),
            ("Which lights are still on, and can you turn them off?", "en"),
        ):
            with self.subTest(text=text):
                self.assertIsNone(recognize_home_extra(text, lang))


class ReadPhrasingExecutionTests(unittest.IsolatedAsyncioTestCase):
    async def test_english_sensor_reply_uses_live_read_only(self):
        request = recognize_home_extra("What is the temperature in the bathroom?", "en")
        state = home_with("sensor.termometro_bagno_temperature", "21.50", area="bagno",
                          attrs={"device_class": "temperature", "unit_of_measurement": "°C"})
        result = await execute_home_extra(state, request)
        self.assertEqual(result.text, "The temperature in the bathroom is 21.5 degrees Celsius.")
        state.hass.call_service.assert_not_called()

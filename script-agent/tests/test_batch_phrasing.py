"""Keep the intended room, domain and order of each spoken clause."""
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock

import command_batch as batch
from named_devices import _STUDIO_LIGHT


class BatchPhrasingTests(unittest.TestCase):
    def test_coordinated_and_locative_lights(self):
        cases = (
            ("Spegni salone e cucina.", "it", ("spegni salone", "spegni cucina")),
            ("Turn off the living room and kitchen lights.", "en-GB",
             ("turn off the living room light", "turn off the kitchen light")),
            ("Switch off the kitchen, living room, and hallway lights.", "en",
             ("switch off the kitchen light", "switch off the living room light", "switch off the hallway light")),
            ("Spegni in camera da letto, poi in soggiorno e infine in corridoio.", "it",
             ("spegni in camera da letto", "spegni in soggiorno", "spegni in corridoio")),
            ("Turn the light off in the bedroom, then in the living room and finally in the hallway.", "en",
             ("turn the light off in the bedroom", "turn the light off in the living room",
              "turn the light off in the hallway")),
            ("Turn off the living room lights and turn off the kitchen light.", "en",
             ("turn off the living room lights", "turn off the kitchen light")),
            ("Switch off the kitchen light and the study lamp.", "en",
             ("switch off the kitchen light", "switch off the study lamp")),
            ("Spegni la luce del bagno e la luce della cucina.", "it",
             ("spegni la luce del bagno", "spegni la luce della cucina")),
        )
        for text, language, expected in cases:
            with self.subTest(text=text):
                self.assertEqual(batch.split(text, language), expected)

    def test_leading_room_keeps_explicit_light_and_fan_distinct(self):
        for text, language, expected in (
            ("In bagno spegni prima la luce e poi accendi l'aspiratore.", "it",
             ("spegni la luce in bagno", "accendi l'aspiratore in bagno")),
            ("In the bathroom, switch off the light first, then turn on the extractor fan.", "en",
             ("switch off the light in the bathroom", "turn on the extractor fan in the bathroom")),
            ("In the bathroom, turn on the bathroom fan and switch off the light.", "en",
             ("turn on the bathroom fan", "switch off the light in the bathroom")),
        ):
            with self.subTest(text=text):
                self.assertEqual(batch.split(text, language), expected)
        self.assertEqual(batch.split("In the bathroom, switch off the kitchen light and turn on the fan", "en"), ())

    def test_english_shared_room_pins_targets_in_spoken_order(self):
        cases = (
            ("Set the light to white and turn on the heating in the study.",
             ("set the light in the study to white", "turn on the heating in the study"),
             (_STUDIO_LIGHT, "studio")),
            ("Turn on the heating and set the study light to white.",
             ("turn on the heating in the study", "set the study light to white"),
             ("studio", _STUDIO_LIGHT)),
            ("Turn the heating on and set the study light to white.",
             ("turn the heating on in the study", "set the study light to white"),
             ("studio", _STUDIO_LIGHT)),
            ("Set the kitchen light to white and turn on the heating in the study.",
             ("set the kitchen light to white", "turn on the heating in the study"), ()),
        )
        for text, expanded, targets in cases:
            with self.subTest(text=text):
                self.assertEqual(batch.shared_room(batch.split(text, "en")), (expanded, targets))

    def test_read_clauses_stay_distinct_and_exact(self):
        cases = (
            ("First switch off the living room light, then tell me the temperature in there.", "en",
             ("switch off the living room light", "tell me the temperature in the living room")),
            ("Prima spegni la luce del salone, poi dimmi che temperatura c'è lì.", "it",
             ("spegni la luce del salone", "dimmi che temperatura c'è in salone")),
            ("Turn the bathroom fan off first, then check the humidity in the bathroom.", "en",
             ("turn the bathroom fan off", "check the humidity in the bathroom")),
            ("Accendi il riscaldamento in camera, poi dimmi in quali stanze è acceso.", "it",
             ("accendi il riscaldamento in camera", "dimmi in quali stanze è acceso il riscaldamento")),
        )
        for text, language, expected in cases:
            with self.subTest(text=text):
                self.assertEqual(batch.split(text, language), expected)
        self.assertEqual(batch.split("Switch off the living room light and tell me a joke", "en"),
                         ("switch off the living room light", "tell me a joke"))
        parts = batch.split("Switch off the living room and kitchen lights, then tell me the temperature in there", "en")
        self.assertEqual(parts[-1], "tell me the temperature in there")

    def test_explicit_thermostat_and_heater_stay_in_their_rooms(self):
        cases = (
            ("Set the second study thermostat to 22 degrees, then turn off the heating in the study.", "en",
             ("set the second study thermostat to 22 degrees", "turn off the heating in the study")),
            ("Imposta il termostato del secondo studio a 22 gradi e poi spegni il riscaldamento nello studio.", "it",
             ("imposta il termostato del secondo studio a 22 gradi", "spegni il riscaldamento nello studio")),
        )
        for text, language, expected in cases:
            with self.subTest(text=text):
                self.assertEqual(batch.shared_room(batch.split(text, language)), (expected, ()))

    def test_domain_and_uncertainty_are_never_discarded(self):
        self.assertEqual(batch.split("Accendi i termosifoni di studio e corridoio.", "it"),
                         ("accendi i termosifoni di studio", "accendi i termosifoni in corridoio"))
        self.assertEqual(batch.split("Turn on the radiators in the study and hallway.", "en"),
                         ("turn on the radiators in the study", "turn on the radiators in the hallway"))
        for text, language in (
            ("Turn off the heating in the study and kitchen lights.", "en"),
            ("Turn off the bathroom fan and kitchen.", "en"),
            ("Turn off the kitchen light and not the living room light.", "en"),
            ("Turn off the kitchen light and maybe switch off the fan.", "en"),
            ("Turn off the kitchen light when I leave, then switch off the fan.", "en"),
            ("Turn off the kitchen light and switch off the fan after sunset.", "en"),
            ("Turn off the kitchen light and", "en"),
            ("Accendi il salone e non spegnere la cucina.", "it"),
            ("Accendi la ventola del bagno e cucina.", "it"),
            ("Accendi il salone e spegni la ventola se fa caldo.", "it"),
        ):
            with self.subTest(text=text):
                self.assertEqual(batch.split(text, language), ())

    def test_temperature_half_is_one_value(self):
        self.assertEqual(batch.split("Metti lo studio a 22 gradi e mezzo e spegni la cucina", "it"),
                         ("metti lo studio a 22 gradi e mezzo", "spegni la cucina"))
        self.assertIsNone(batch.split("Set the study thermostat to 22 and a half degrees.", "en"))


class BatchEnglishOutcomeTests(unittest.IsolatedAsyncioTestCase):
    async def test_fan_and_white_descriptions_use_validated_parameters(self):
        fan = SimpleNamespace(tool_id="script_agent_ventola_bagno", variables={"action": "on"})
        white = SimpleNamespace(tool_id="script_agent_bianco_studio", variables={"kelvin": 2700})
        fan_target = "switch.ventola_bagno"
        labels = (batch.describe(SimpleNamespace(calls=[fan], targets=(fan_target,), source=""), "en"),
                  batch.describe(SimpleNamespace(calls=[white], targets=(_STUDIO_LIGHT,), source="studio-white",
                                                 _direct_light=None), "en"))
        self.assertEqual(labels, ("Turn on the bathroom fan for 15 minutes", "Set the study light to warm white"))
        hass = SimpleNamespace(_registry_command=AsyncMock(return_value=[
            {"entity_id": fan_target, "state": "on"},
            {"entity_id": _STUDIO_LIGHT, "state": "on",
             "attributes": {"color_mode": "color_temp", "color_temp_kelvin": 2700}},
        ]))
        plan = SimpleNamespace(kind="accepted", calls=[fan, white], targets=(fan_target, _STUDIO_LIGHT),
                               results=[{"status": "accepted"}] * 2, _labels=labels, _routes=(None, None))
        self.assertEqual(await batch.outcome(hass, plan, "en"),
                         "I turned on the bathroom fan for 15 minutes and set the study light to warm white.")


if __name__ == "__main__":
    unittest.main()

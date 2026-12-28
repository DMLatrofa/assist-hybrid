import unittest

from catalog_guard import grounded


CATALOG = [
    {"id": "lamp", "kind": "light", "names": ["pantry", "dispensa", "pantry light"],
     "ops": ["on", "off", "set"], "area": "Dispensa", "primary": True},
    {"id": "strip", "kind": "light", "names": ["pantry LED", "LED dispensa"],
     "ops": ["on", "off", "set"], "area": "Dispensa", "primary": False},
    {"id": "utility_lamp", "kind": "light", "names": ["utility room", "lavanderia"],
     "ops": ["on", "off", "set"], "area": "Lavanderia", "primary": True},
    {"id": "utility_heat", "kind": "heating", "names": ["utility room", "lavanderia"],
     "ops": ["on", "off", "set"], "area": "Lavanderia"},
    {"id": "humidity", "kind": "humidity", "names": ["pantry", "dispensa"],
     "ops": ["read"], "area": "Dispensa"},
]


def action(target, operation, **values):
    return {"id": target, "op": operation, **values}


class CatalogSemanticsTests(unittest.TestCase):
    def assert_grounding(self, expected, cases, rows=CATALOG):
        for utterance, language, proposal in cases:
            with self.subTest(utterance=utterance, proposal=proposal):
                self.assertEqual(grounded(utterance, language, rows, proposal), expected)

    def test_direct_and_conversational_requests(self):
        self.assert_grounding(True, [
            ("The pantry light off, please.", "en-GB", [action("lamp", "off")]),
            ("Riesci a spegnere la lampada della dispensa?", "it-IT", [action("lamp", "off")]),
            ("La luce della dispensa, me la spegni?", "it", [action("lamp", "off")]),
            ("Could I have the pantry light at thirty-five percent, please?", "en",
             [action("lamp", "set", brightness=35)]),
            ("Dim the pantry light to thirty-five percent, please.", "en",
             [action("lamp", "set", brightness=35)]),
            ("Mi porti il termostato della lavanderia a 20,5 gradi?", "it",
             [action("utility_heat", "set", degrees=20.5)]),
            ("Mi dici quanta umidità c’è in dispensa?", "it", [action("humidity", "read")]),
        ])

    def test_quoted_and_reported_commands_do_not_request_actions(self):
        self.assert_grounding(False, [
            ('The note says "turn the pantry light off".', "en", [action("lamp", "off")]),
            ('Please repeat "switch off the pantry light".', "en", [action("lamp", "off")]),
            ('Come si traduce «spegni la luce della dispensa»?', "it", [action("lamp", "off")]),
            ('Mi hanno detto di spegnere la luce della dispensa.', "it", [action("lamp", "off")]),
            ('Please turn off the pantry light and repeat "turn off the utility room light".', "en",
             [action("lamp", "off"), action("utility_lamp", "off")]),
            ("Switch off the pantry light, then 'switch off the utility room light'.", "en",
             [action("lamp", "off"), action("utility_lamp", "off")]),
            ("Spegni la luce della dispensa, poi 'spegni la luce della lavanderia'.", "it",
             [action("lamp", "off"), action("utility_lamp", "off")]),
        ])

    def test_speakers_offers_do_not_request_actions(self):
        self.assert_grounding(False, [
            ("Would you like me to switch off the pantry light?", "en", [action("lamp", "off")]),
            ("Vuoi che ti spenga la luce della dispensa?", "it", [action("lamp", "off")]),
        ])

    def test_negated_and_uncertain_requests_are_not_approved(self):
        self.assert_grounding(False, [
            ("I'd rather you didn't switch off the pantry light.", "en", [action("lamp", "off")]),
            ("Non vorrei che spegnessi la luce della dispensa.", "it", [action("lamp", "off")]),
            ("Spegni la luce della dispensa ma lascia accesa quella della lavanderia.", "it",
             [action("lamp", "off"), action("utility_lamp", "off")]),
            ("Would it be unwise to turn off the pantry light?", "en", [action("lamp", "off")]),
        ])

    def test_room_device_and_value_must_match_exactly(self):
        self.assert_grounding(False, [
            ("Set the pantry light to thirty-five percent.", "en",
             [action("utility_lamp", "set", brightness=35)]),
            ("Set the pantry light to thirty-five percent.", "en", [action("lamp", "set", brightness=53)]),
            ("Set the pantry light to thirty-five percent.", "en", [action("lamp", "on")]),
            ("Turn off the pantry LED.", "en", [action("lamp", "off")]),
            ("Porta il termostato della lavanderia a 20,5 gradi.", "it",
             [action("utility_heat", "set", degrees=20)]),
            ("Abbassa di cinque gradi il termostato della lavanderia.", "it",
             [action("utility_heat", "set", degrees=5)]),
            ("Can you check the humidity in the pantry?", "en", [action("lamp", "on")]),
        ])

    def test_compound_requests_require_every_action_in_order(self):
        utterance = "Switch off the pantry light, then set the utility room thermostat to 19 degrees."
        light = action("lamp", "off")
        thermostat = action("utility_heat", "set", degrees=19)
        self.assert_grounding(True, [(utterance, "en", [light, thermostat])])
        self.assert_grounding(False, [
            (utterance, "en", [light]),
            (utterance, "en", [thermostat]),
            (utterance, "en", [thermostat, light]),
            (utterance, "en", [light, action("utility_heat", "set", degrees=20)]),
            ("Spegni la luce della dispensa e poi abbassa la tapparella.", "it", [light]),
        ])

    def test_ambiguous_names_do_not_select_an_arbitrary_device(self):
        duplicate = {"id": "other_lamp", "kind": "light", "names": ["pantry light"],
                     "ops": ["on", "off"], "area": "Ripostiglio"}
        self.assert_grounding(False, [
            ("Please turn off the light.", "en", [action("lamp", "off")]),
            ("Please turn off the pantry light.", "en", [action("lamp", "off")]),
            ("Please turn off the pantry light.", "en", [action("other_lamp", "off")]),
        ], [*CATALOG, duplicate])

    def test_time_and_conditions_are_not_immediate_changes(self):
        self.assert_grounding(False, [
            ("Switch the pantry light off at 7 pm.", "en", [action("lamp", "off")]),
            ("Turn the pantry light on for twenty minutes.", "en", [action("lamp", "on")]),
            ("Spegni la luce della dispensa alle nove.", "it", [action("lamp", "off")]),
            ("Accendi la luce della dispensa se fa buio.", "it", [action("lamp", "on")]),
            ("Turn off the pantry light and then in an hour turn off the utility room light.", "en",
             [action("lamp", "off"), action("utility_lamp", "off")]),
            ("Spegni la luce della dispensa e poi riaccendila.", "it",
             [action("lamp", "off"), action("lamp", "on")]),
        ])

    def test_context_must_not_erase_a_command_or_guess_an_unrelated_object(self):
        off = action("lamp", "off")
        on = action("lamp", "on")
        self.assert_grounding(False, [
            ("I'm about to give an example. Switch on the pantry light.", "en", [on]),
            ("Sto per dettare un esempio. Accendi la luce in dispensa.", "it", [on]),
            ("I'm working in the room next to the pantry. Switch on the light in there.", "en", [on]),
            ("Lavoro nella stanza accanto alla dispensa. Spegni la luce lì.", "it", [off]),
            ("Vorrei controllare l'umidità in dispensa. Accendi la luce in dispensa.", "it", [on]),
            ("I'd like to check the humidity in the pantry. Turn the pantry light on.", "en", [on]),
            ("Turn on the pantry light to read and lower the heating to eighteen degrees.", "en", [on]),
            ("Accendi la luce in dispensa per leggere e abbassa il riscaldamento.", "it", [on]),
            ("Could you do two things in the pantry? Turn on the light and then.", "en", [on]),
            ("Could you do two things in the pantry? Turn on the pantry light and switch off the utility room light.",
             "en", [on, action("utility_lamp", "off")]),
            ("I've moved the radio next to the utility room radiator. Switch it off.", "en",
             [action("utility_heat", "off")]),
            ("Ho spostato la radio accanto al termosifone in lavanderia. Spegnila.", "it",
             [action("utility_heat", "off")]),
            ("I turned the pantry light on.", "en", [on]),
            ("The pantry light switched off.", "en", [off]),
            ("Spegni pure la luce in dispensa solo se è giorno.", "it", [off]),
        ])

    def test_bounded_context_and_explicit_scope(self):
        light = action("utility_lamp", "on")
        heat = action("utility_heat", "off")
        self.assert_grounding(True, [
            ("Sto lavorando in lavanderia. Puoi accendere la luce lì?", "it", [light]),
            ("I'm working in the utility room. Please turn the light on in there.", "en", [light]),
            ("The utility room light is off. Would you switch it on?", "en", [light]),
            ("Could you do two things in the utility room? Switch off the heating and turn on the light.",
             "en", [heat, light]),
            ("In lavanderia spegni il riscaldamento, poi la luce.", "it",
             [heat, action("utility_lamp", "off")]),
        ])

    def test_sensor_preamble_cannot_authorize_a_write_or_change_rooms(self):
        question = "I want to see if the pantry is humid. What humidity is the pantry sensor showing?"
        self.assert_grounding(True, [
            (question, "en", [action("humidity", "read")]),
            ("Prima di lavorare in dispensa, mi leggi il valore di umidità lì?", "it",
             [action("humidity", "read")]),
        ])
        self.assert_grounding(False, [
            (question, "en", [action("lamp", "on")]),
            ("I'd like to know if the utility room is humid. What is the pantry humidity?",
             "en", [action("humidity", "read")]),
            ("Vorrei sapere se la dispensa è umida. Accendi la luce della dispensa e poi dimmi l'umidità?",
             "it", [action("lamp", "on")]),
        ])

    def test_omitted_verb_carries_no_parameters_and_requires_a_scoped_target(self):
        self.assert_grounding(False, [
            ("Switch off the utility room radiator, then the light.", "en",
             [action("utility_heat", "off"), action("utility_lamp", "off")]),
            ("In the utility room, set the heating to 19 degrees, then the light.", "en",
             [action("utility_heat", "set", degrees=19), action("utility_lamp", "on")]),
            ("In the utility room, turn on the heating, then the light.", "en",
             [action("utility_heat", "on"), action("utility_lamp", "off")]),
        ])

    def test_inheritance_rejects_pending_time_other_places_and_conflicting_verbs(self):
        off = action("lamp", "off")
        heat = action("utility_heat", "off")
        self.assert_grounding(False, [
            ("Vorrei leggere un libro in dispensa dopo pranzo. Spegni la luce lì.", "it", [off]),
            ("I'd like to read a book in the pantry after lunch. Turn off the light in there.", "en", [off]),
            ("I need to find my keys in the room across from the pantry. Turn off the light in there.",
             "en", [off]),
            ("Spegni la luce della dispensa, poi scalda il termosifone in lavanderia.", "it", [off, heat]),
            ("Spegni la luce della dispensa, poi accendilo in lavanderia.", "it",
             [off, action("utility_lamp", "on")]),
            ("Spegni il riscaldamento in lavanderia, poi accendila in dispensa.", "it",
             [heat, action("lamp", "on")]),
        ])

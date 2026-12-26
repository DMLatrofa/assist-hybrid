import unittest

from alias_language import is_alias_request, parse_alias_request, safe_alias


class AliasLanguageTests(unittest.TestCase):
    def test_definitions_extract_literal_alias_and_destination(self):
        samples = (
            ("quando dico luce a destra intendo luce X", ("luce a destra", "luce X")),
            ('Da ora in poi, QUANDO DICO "Luce a destra", INTENDO "Luce X".',
             ("Luce a destra", "Luce X")),
            ("Quando dico: «Luce dell’entrata», intendo: “Lampada Hobby  2”!",
             ("Luce dell’entrata", "Lampada Hobby 2")),
            ("quando dico 'Luce dell'ingresso',intendo 'Lampada Nòrd'",
             ("Luce dell'ingresso", "Lampada Nòrd")),
        )
        for text, expected in samples:
            with self.subTest(text=text):
                self.assertTrue(is_alias_request(text))
                self.assertEqual(parse_alias_request(text), expected)

    def test_add_alias_needs_an_unambiguous_separator(self):
        samples = (
            ("Aggiungi l’alias ‘Luce a destra’ a ‘Lampada a muro’.",
             ("Luce a destra", "Lampada a muro")),
            ("Aggiungi alias Scrivania a Lampada", ("Scrivania", "Lampada")),
        )
        for text, expected in samples:
            with self.subTest(text=text):
                self.assertTrue(is_alias_request(text))
                self.assertEqual(parse_alias_request(text), expected)
        self.assert_blocked("Aggiungi alias Luce a destra a Lampada a muro")
        self.assert_blocked("Aggiungi alias Scrivania a a Lampada")

    def test_incomplete_or_uncertain_definitions_stay_in_alias_handling(self):
        for text in (
            "Quando dico",
            "quando dico scrivania",
            "quando dico intendo lampada",
            "quando dico scrivania intendo",
            "quando dico “scrivania, intendo lampada",
            "Quando dico scrivania intendo lampada?",
            "Quando dico scrivania intendo lampada oppure studio",
            "Non aggiungere l'alias scrivania a lampada",
            "Non quando dico scrivania intendo lampada",
            "Quando non dico scrivania intendo lampada",
            "Se quando dico scrivania intendo lampada",
            "Se dico scrivania, intendo lampada",
            "Potresti aggiungere l’alias scrivania a lampada?",
        ):
            with self.subTest(text=text):
                self.assert_blocked(text)

    def test_explicit_alias_can_be_recovered_when_only_destination_is_missing(self):
        samples = (
            ('Quando dico "Lampada laterale".', ("Lampada laterale", "")),
            ("Quando dico lampada laterale, intendo", ("lampada laterale", "")),
        )
        for text, expected in samples:
            with self.subTest(text=text):
                self.assertEqual(parse_alias_request(text, allow_missing_destination=True), expected)
        for text in ("Quando dico", "Quando dico non accendere", "Quando dico lampada?"):
            with self.subTest(text=text), self.assertRaises(ValueError):
                parse_alias_request(text, allow_missing_destination=True)

    def test_compound_requests_cannot_create_aliases_or_fall_through(self):
        for text in (
            "Quando dico scrivania intendo lampada, e spegni sala",
            "Quando dico scrivania intendo lampada e abbassala",
            "Quando dico scrivania intendo lampada poi accendila",
            "Spegni sala e quando dico scrivania intendo lampada",
            "Quando dico scrivania intendo lampada; chiudi il garage",
            "Quando dico scrivania intendo lampada e cucina",
            "quando dico scrivania intendo lampada quando dico studio intendo luce",
        ):
            with self.subTest(text=text):
                self.assert_blocked(text)

    def test_alias_labels_cannot_be_confirmation_action_or_grammar(self):
        for alias in (
            "sì", "si", "NO", "annulla", "conferma", "lascia stare", "stop",
            "accendi la lampada", "lampada spegni", "alzala", "attiva scena",
            "porta lo studio a 22 gradi", "potresti aprire il garage",
            "{name}", "luce [rossa]", "luce (rossa)", "luce|rossa", "<luce>",
            "luce.*", "light.luce_x", "luce_x", "abcdef0123456789abcdef0123456789",
            "luce\x00rossa", "\tluce", "luce\nrossa", "luce\u202erossa", "luce\u200brossa",
        ):
            with self.subTest(alias=alias):
                self.assertFalse(safe_alias(alias))
                self.assert_blocked(f'Quando dico "{alias}" intendo lampada')
        for alias in ("Luce a destra", "LED 2", "Luce dell’ingresso", "Luce Hobby-Est",
                      "Luce à", "Porta d’Ingresso"):
            with self.subTest(alias=alias):
                self.assertTrue(safe_alias(alias))

    def test_malformed_markers_and_technical_destinations_stay_in_alias_handling(self):
        for text in (
            "Quando\ndico scrivania intendo lampada",
            "Quan\x00do dico scrivania intendo lampada",
            "Quando di\u200bco scrivania intendo lampada",
            "Quando dico scrivania intendo light.lampada",
            "Quando dico scrivania intendo <light>",
        ):
            with self.subTest(text=text):
                self.assert_blocked(text)

    def test_ordinary_commands_and_dialogue_do_not_enter_alias_handling(self):
        for text in (
            "Accendi la luce a destra!", "Imposta lo studio a 22 gradi", "Chiama mamma",
            "Sì.", "Annulla", "Come si dice scrivania in inglese?", "Qual è l’alias di quella luce?",
        ):
            with self.subTest(text=text):
                self.assertFalse(is_alias_request(text))
                self.assertIsNone(parse_alias_request(text))

    def assert_blocked(self, text):
        self.assertTrue(is_alias_request(text))
        with self.assertRaises(ValueError) as error:
            parse_alias_request(text)
        self.assertTrue(str(error.exception))

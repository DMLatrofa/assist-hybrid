"""The local conversation proposes only exact, room-scoped preferences."""

from copy import deepcopy
import unittest

from room_lights_chat import parse


def room(area, name, aliases, *lights):
    return {
        "id": area,
        "name": name,
        "aliases": list(aliases),
        "target": lights[0][0] if lights else None,
        "custom": False,
        "options": [{"id": target, "name": label} for target, label in lights],
        "reason": "",
    }


class RoomLightsChatTests(unittest.TestCase):
    def setUp(self):
        self.rooms = [
            room("cucina", "Cucina", ["cucina"],
                 ("light.k", "Luce cucina"), ("light.v", "Luce veranda")),
            room("soggiorno", "Soggiorno", ["salone", "soggiorno"],
                 ("light.s", "Luce salone"), ("light.p", "Luce piantana")),
            room("studio", "Studio", ["studio"], ("light.sm", "Scrivania")),
            room("studio_hobby", "Studio Hobby", ["studio hobby"], ("light.sh", "LampadaHobby")),
        ]

    def assertChange(self, request, area, target, aliases, pending=None):
        answer = parse(request, self.rooms, pending)
        self.assertEqual(answer.get("change"), {
            "area": area, "target": target, "aliases": aliases,
        }, answer)
        self.assertNotIn("pending", answer)
        return answer["message"]

    def test_english_room_setup(self):
        for english, italian in [
            ("Show settings", "Mostra configurazione"),
            ("For Studio use Scrivania", "Per Studio usa Scrivania"),
            ("Add lounge to soggiorno", "Aggiungi lounge a soggiorno"),
            ("When I say lounge I mean soggiorno", "Quando dico lounge intendo soggiorno"),
        ]:
            self.assertEqual(parse(english, self.rooms), parse(italian, self.rooms))
        self.assertIn("change", parse("Add lounge to soggiorno", self.rooms))

    def test_selects_existing_option_for_all_short_names(self):
        self.assertChange("Per cucina usa Luce cucina", "cucina", "light.k", ["cucina"])
        self.assertChange("Per la cucina usa la luce veranda.", "cucina", "light.v", ["cucina"])
        message = self.assertChange(
            "Quando dico accendi il salone intendo la piantana",
            "soggiorno", "light.p", ["salone", "soggiorno"],
        )
        self.assertIn("«salone», «soggiorno»", message)

    def test_defines_adds_and_removes_aliases(self):
        self.assertChange("Quando dico sala intendo Luce salone",
                          "soggiorno", "light.s", ["salone", "soggiorno", "sala"])
        self.assertChange("Quando dico «accendi la sala», intendo la piantana",
                          "soggiorno", "light.p", ["salone", "soggiorno", "sala"])
        self.assertChange("Aggiungi sala a soggiorno",
                          "soggiorno", "light.s", ["salone", "soggiorno", "sala"])
        self.assertChange("Aggiungi l’alias «stanza a hobby» a soggiorno",
                          "soggiorno", "light.s", ["salone", "soggiorno", "stanza a hobby"])
        self.rooms[1]["aliases"].append("sala")
        self.assertChange("Rimuovi sala da soggiorno",
                          "soggiorno", "light.s", ["salone", "soggiorno"])
        for request in ("Aggiungi sala a soggiorno", "Rimuovi cucina da cucina"):
            self.assertNotIn("change", parse(request, self.rooms))

    def test_targeting_is_exact_and_respects_room_boundaries(self):
        self.assertChange("Per Studio usa Scrivania", "studio", "light.sm", ["studio"])
        self.assertChange("Per Studio Hobby usa LampadaHobby", "studio_hobby", "light.sh", ["studio hobby"])
        for request in (
            "Per Studio usa LampadaHobby", "Per Studio Hobb usa LampadaHobby", "Per Studio Hobby usa Scrivania",
            "Per cucina usa Luce salone", "Per cucina usa light.v",
            "Quando dico salone intendo Luce veranda", "Aggiungi cucina a soggiorno",
            "Rimuovi soggiorno da cucina",
        ):
            with self.subTest(request=request):
                self.assertNotIn("change", parse(request, self.rooms))

    def test_reset_and_read_only_configuration(self):
        self.assertNotIn("change", parse("Ripristina cucina", self.rooms))
        self.rooms[0]["custom"] = True
        snapshot = deepcopy(self.rooms)
        self.assertEqual(parse("Ripristina cucina", self.rooms)["change"],
                         {"area": "cucina", "reset": True})
        config = parse("Quali sono le luci principali?", self.rooms)
        self.assertEqual(set(config), {"message"})
        self.assertIn("Cucina uses Luce cucina", config["message"])
        self.assertIn("Studio Hobby uses LampadaHobby", config["message"])
        self.assertIn("«salone», «soggiorno»", config["message"])
        self.assertEqual(self.rooms, snapshot)

    def test_clarifies_missing_destination_and_missing_alias(self):
        first = parse("Quando dico sala…", self.rooms)
        self.assertNotIn("change", first)
        self.assertIn("light", first["message"])
        self.assertChange("la luce salone", "soggiorno", "light.s",
                          ["salone", "soggiorno", "sala"], first["pending"])
        first = parse("Aggiungi a soggiorno", self.rooms)
        self.assertEqual(first["pending"]["field"], "alias")
        self.assertChange("la sala", "soggiorno", "light.s",
                          ["salone", "soggiorno", "sala"], first["pending"])

    def test_keeps_fields_for_clarifications_without_changing_state(self):
        snapshot = deepcopy(self.rooms)
        first = parse("Per cucina usa", self.rooms)
        pending = first["pending"]
        pending_snapshot = deepcopy(pending)
        self.assertChange("la luce veranda", "cucina", "light.v", ["cucina"], pending)
        self.assertEqual(pending, pending_snapshot)
        self.assertEqual(self.rooms, snapshot)
        self.assertEqual(parse("Annulla", self.rooms, pending),
                         {"message": "Change canceled."})

    def test_ambiguity_can_be_resolved_with_an_explicit_room(self):
        self.rooms[2]["options"].append({"id": "light.prova", "name": "Luce prova"})
        self.rooms[3]["options"].append({"id": "light.prova_hobby", "name": "Luce prova"})
        first = parse("Quando dico lavoro intendo Luce prova", self.rooms)
        self.assertNotIn("change", first)
        self.assertIn("«Studio», «Studio Hobby»", first["message"])
        self.assertChange("Per Studio Hobby", "studio_hobby", "light.prova_hobby",
                          ["studio hobby", "lavoro"], first["pending"])

    def test_room_name_can_also_be_another_rooms_light_name(self):
        self.rooms[1]["options"].append({"id": "light.studio", "name": "Studio"})
        first = parse("Quando dico lavoro intendo Studio", self.rooms)
        self.assertNotIn("change", first)
        self.assertIn("«Studio», «Soggiorno»", first["message"])
        self.assertChange("Soggiorno", "soggiorno", "light.studio",
                          ["salone", "soggiorno", "lavoro"], first["pending"])

    def test_negated_ambiguous_and_physical_requests_never_propose_changes(self):
        pending = parse("Quando dico sala", self.rooms)["pending"]
        for request in (
            "Accendi il salone", "Spegni la luce veranda", "Non usare Luce veranda per cucina",
            "Per cucina usa Luce veranda o Luce cucina", "Per cucina usa Luce veranda?",
            "Quando dico sala intendo non accendere la luce salone",
            "Quando dico sala intendo Luce salone ma non salvare", "Non ripristinare cucina",
            "Quando dico non accendi il salone intendo la piantana", "Sì", "Confermo",
        ):
            with self.subTest(request=request):
                self.assertNotIn("change", parse(request, self.rooms))
                self.assertNotIn("change", parse(request, self.rooms, pending))
        missing_alias = parse("Aggiungi a soggiorno", self.rooms)["pending"]
        self.assertNotIn("change", parse("Accendete il salone", self.rooms, missing_alias))

    def test_refuses_alias_change_without_an_existing_main_light(self):
        self.rooms.append(room("ingresso", "Ingresso", ["ingresso"]))
        self.assertNotIn("change", parse("Aggiungi atrio a ingresso", self.rooms))
        self.assertNotIn("change", parse("Per ingresso usa Luce veranda", self.rooms))


if __name__ == "__main__":
    unittest.main()

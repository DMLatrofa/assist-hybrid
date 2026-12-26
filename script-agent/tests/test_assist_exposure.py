"""An exposed and explicitly approved light group can keep its members private."""
import unittest
from copy import deepcopy

from action_validation import validate_proposals
from conversation import ConversationCoordinator, script_availability
from fast_intents import LightFastPath
from models import Area, Entity
from test_named_devices import CORRIDOR, LIGHTS, MEMBERS, adapter, setup_devices


class AssistExposureTests(unittest.IsolatedAsyncioTestCase):
    def group_only(self):
        state = setup_devices()
        for member in MEMBERS:
            del state.hass_info.entities[member]
        state.set_home_info(state.hass_info)
        return state

    async def test_only_the_group_is_addressable_and_both_lights_are_checked(self):
        state = self.group_only()
        agent = ConversationCoordinator(state)
        for verb, action in (("Accendi", "on"), ("Spegni", "off")):
            plan = await agent.plan(verb, f"{verb} led corridoio", "it")
            self.assertEqual(plan.targets, (CORRIDOR,), plan.issues)
            self.assertEqual([call.variables for call in plan.calls],
                             [{"target": CORRIDOR, "action": action}])
            self.assertEqual(set(script_availability(state, plan.calls[0]).required),
                             {CORRIDOR, *MEMBERS})
        for member in MEMBERS:
            self.assertTrue(validate_proposals(state, "Accendi led corridoio",
                                               [(LIGHTS, {"target": member, "action": "on"})])[1])
        state.hass.call_service.assert_not_called()

    def test_group_only_needs_exact_members_in_both_registries(self):
        for case in ("missing", "nested", "renamed", "extra", "removed", "unexposed", "partial"):
            with self.subTest(case=case):
                state = self.group_only()
                info = state.hass_info
                catalog = info.catalog_entities
                if case == "missing":
                    del catalog[MEMBERS[0]]
                elif case == "nested":
                    catalog[MEMBERS[0]].platform = "group"
                elif case == "renamed":
                    catalog[MEMBERS[0]].entity_id = "light.other"
                elif case == "extra":
                    catalog[CORRIDOR].attributes["entity_id"].append("light.other")
                elif case == "removed":
                    del catalog[CORRIDOR]
                elif case == "unexposed":
                    del info.entities[CORRIDOR]
                elif case == "partial":
                    info.entities[MEMBERS[0]] = deepcopy(catalog[MEMBERS[0]])
                state.set_home_info(info)
                self.assertIsNone(LightFastPath().recognize(state, "Accendi led corridoio", "it"))
                self.assertTrue(validate_proposals(state, "Accendi led corridoio",
                               [(LIGHTS, {"target": "LED corridoio", "action": "on"})])[1])

    async def test_kitchen_and_bedroom_are_individual_lights_only_if_exposed(self):
        state = setup_devices()
        agent = ConversationCoordinator(state)
        for key, label, room in (("light.cucina_principale", "Luce cucina", "cucina"),
                                 ("light.camera_principale", "Luce camera da letto", "camera_da_letto")):
            info = state.hass_info
            info.areas.setdefault(room, Area(room, room.replace('_', ' ')))
            info.entities[key] = Entity(key, label, area_id=room, platform="switch_as_x")
            info.catalog_entities[key] = deepcopy(info.entities[key])
            state.tools[LIGHTS] = adapter(LIGHTS, {label: [key]}, [key])
            state.set_home_info(info)
            plan = await agent.plan(key, "Accendi " + label, "it")
            self.assertEqual(plan.targets, (key,), plan.issues)
            self.assertEqual([call.variables for call in plan.calls], [{"target": key, "action": "on"}])
            del info.entities[key]
            self.assertIsNone(LightFastPath().recognize(state, "Accendi " + label, "it"))

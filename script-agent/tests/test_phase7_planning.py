"""Exercise the Italian light path through the real coordinator and validator."""
import unittest
from concurrent.futures import Future
from types import SimpleNamespace

from conversation import ConversationCoordinator
from diagnostics import Diagnostics
from hass_api import SatelliteInfo
from test_action_validation import state


class InlineExecutor:
    def submit(self, fn, *args):
        future = Future()
        future.set_result(fn(*args))
        return future


class LightPlanningTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.state = state()
        self.state.tools["devices"].name_map["target"]["scrivania"] = ["light.studio"]
        self.state.llama_executor = InlineExecutor()
        self.state.recognizer = SimpleNamespace(get_tool_calls=lambda *_: ([], "nessuna proposta"))
        self.state.diagnostics = Diagnostics()
        self.coord = ConversationCoordinator(self.state)

    async def simulate(self, text, session="a"):
        return await self.coord.handle(session, text, "it", dry_run=True)

    async def test_same_chat_follow_up_without_a_model_proposal(self):
        first = await self.simulate("Accendi scrivania!")
        self.assertEqual(first.kind, "action")
        self.assertEqual(first.calls[0].variables, {"action": "on", "target": "light.studio"})
        second = await self.simulate("Spegnila.")
        self.assertEqual(second.kind, "action")
        self.assertEqual(second.calls[0].variables, {"action": "off", "target": "light.studio"})
        for event in self.state.diagnostics.snapshot():
            stages = [step["stage"] for step in event["stages"]]
            self.assertIn("validation", stages)
            self.assertIn("hassil", stages)
            self.assertNotIn("tools", stages)
        other = await self.simulate("Spegnila.", "b")
        self.assertEqual(other.kind, "clarify")
        self.assertIn("missing-reference", other.issues)

    async def test_reference_cannot_follow_reassigned_alias(self):
        plan = await self.simulate("Accendi scrivania")
        self.assertEqual(plan.targets, ("light.studio",))
        names = self.state.tools["devices"].name_map["target"]
        names.pop("Studio")
        names["scrivania"] = ["light.hobby"]
        self.state.configuration_revision += 1
        self.assertEqual((await self.simulate("Spegnila")).kind, "clarify")

    async def test_change_during_clarification_requires_a_fresh_command(self):
        self.state.recognizer.get_tool_calls = lambda *_: (
            [("devices", {"target": "scrivania", "action": "on"})], "")
        self.assertEqual((await self.simulate("Accendi")).kind, "clarify")
        self.state.tools["devices"].name_map["target"]["scrivania"] = ["light.hobby"]
        self.state.configuration_revision += 1
        reply = await self.simulate("scrivania")
        self.assertNotEqual(reply.kind, "action")
        self.assertIsNone(self.coord.store.get("a").pending)
        fresh = await self.simulate("Accendi scrivania")
        self.assertEqual(fresh.targets, ("light.hobby",))

    async def test_unresolved_pronoun_never_carries_a_synthetic_label_into_next_turn(self):
        self.state.recognizer.get_tool_calls = lambda *_: (
            [("devices", {"target": "Lampada", "action": "off"})], "")
        self.coord.store.get("a").record("accendi lampada in ufficio", "", "accepted", ("light.k2",))
        first = await self.simulate("Spegnila")
        self.assertEqual(first.kind, "clarify")
        self.assertIsNone(self.coord.store.get("a").pending)
        reply = await self.coord.handle("a", "Lampada", "it",
                                        satellite=SatelliteInfo(area_id="kitchen"), dry_run=True)
        self.assertNotEqual(reply.kind, "action")

    async def test_api_tool_profile_is_respected(self):
        self.state.provider_config = SimpleNamespace(tools=SimpleNamespace(kind="api"))
        result = await self.simulate("Accendi scrivania")
        self.assertNotEqual(result.kind, "action")
        stages = self.state.diagnostics.snapshot()[0]["stages"]
        self.assertIn(("tools", "api"), [(s["stage"], s["provider"]) for s in stages])

    async def test_missing_pronoun_target_can_be_given_explicitly(self):
        self.assertEqual((await self.simulate("Spegnila")).kind, "clarify")
        self.state.recognizer.get_tool_calls = lambda *_: (
            [("devices", {"target": "scrivania", "action": "off"})], "")
        reply = await self.simulate("scrivania")
        self.assertEqual(reply.kind, "action")
        self.assertEqual(reply.calls[0].variables, {"action": "off", "target": "light.studio"})

    async def test_outside_grammar_still_reaches_model(self):
        self.state.recognizer.get_tool_calls = lambda *_: (
            [("devices", {"target": "Studio", "action": "on", "brightness": 30})], "")
        result = await self.simulate("imposta Studio al 30%")
        self.assertEqual(result.kind, "action")
        self.assertEqual(result.calls[0].variables["brightness"], 30)
        stages = self.state.diagnostics.snapshot()[0]["stages"]
        self.assertIn("tools", [step["stage"] for step in stages])

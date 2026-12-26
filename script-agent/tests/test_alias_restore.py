"""Physical restoration restores device state without re-verifying the alias."""
import unittest

import alias_admin as aa
from overrides import load
import test_phase5_aliases


class AliasRestoreTests(unittest.TestCase):
    def setUp(self):
        self.fixture = test_phase5_aliases.AliasTests()
        self.fixture.setUp()
        self.addCleanup(self.fixture.tearDown)
        state = self.fixture.state
        state.overrides.scripts.actions["light"] = state.tools["light"].intent_actions
        self.post = self.fixture.post
        self.hass = self.fixture.hass

    def verification(self):
        return self.fixture.client.get("/alias/catalog?kind=entity&id=light.studio").json[
            "verification"]["Studio"]

    def confirm_test(self, result, command="accendi Studio", before="off", after="on"):
        self.hass.observed_states.side_effect = [
            {"light.studio": before}, {"light.studio": after}]
        preview = self.post("/test/preview", {"kind": "entity", "id": "light.studio",
                            "alias": "Studio", "command": command})
        self.assertEqual(preview.status_code, 200, preview.json)
        run = self.post("/test/run", {"token": preview.json["token"], "consent": True})
        self.assertEqual(run.status_code, 200, run.json)
        confirmed = self.post("/test/confirm", {"token": run.json["token"], "result": result})
        self.assertEqual(confirmed.status_code, 200, confirmed.json)
        self.assertTrue(confirmed.json.get("restore_token"), confirmed.json)
        return confirmed.json

    def preview_restore(self, restore_token):
        preview = self.post("/test/preview", {"restore_token": restore_token})
        self.assertEqual(preview.status_code, 200, preview.json)
        self.assertEqual(preview.json["target"], ["entity", "light.studio"])
        self.assertEqual(preview.json["observed"], ["light.studio"])
        self.hass.call_service.assert_awaited_once()
        return preview.json

    def assert_verification_preserved(self, original):
        self.assertEqual(self.verification(), original)
        records = load(self.fixture.state.overrides_path).alias_verifications
        record = next(iter(records.values()))
        self.assertEqual(record["status"], original["status"])
        self.assertEqual(record["timestamp"], original["timestamp"])

    def test_confirm_restoration_preserves_wrong_verification(self):
        confirmed = self.confirm_test("wrong")
        original = self.verification()
        self.assertEqual(original["status"], aa.FIX)
        self.assertEqual(confirmed["restore"], "spegnere")
        restore_token = confirmed["restore_token"]
        forged = self.post("/test/preview", {"restore_token": restore_token,
                           "command": "accendi A"})
        self.assertEqual(forged.status_code, 400, forged.json)
        self.assertEqual(self.post("/test/preview", {"restore_token": []}).status_code, 409)
        preview = self.preview_restore(restore_token)
        self.assertEqual(preview["command"], "spegni Studio")
        self.assertEqual(self.post("/test/preview", {"restore_token": restore_token}).status_code, 409)
        self.assertEqual(self.post("/test/run", {"token": preview["token"]}).status_code, 400)
        self.hass.call_service.assert_awaited_once()
        self.hass.observed_states.side_effect = [{"light.studio": "on"}, {"light.studio": "off"}]
        run = self.post("/test/run", {"token": preview["token"], "consent": True})
        self.assertEqual(run.status_code, 200, run.json)
        self.assertEqual(run.json["outcome"], "accepted")
        self.assertEqual(self.hass.call_service.await_count, 2)
        self.assertEqual(self.hass.call_service.call_args.kwargs["service_data"]["variables"],
                         {"target": "light.studio", "action": "off"})
        result = self.post("/test/confirm", {"token": run.json["token"], "result": "correct"})
        self.assertEqual(result.status_code, 200, result.json)
        self.assertEqual(result.json["status"], aa.FIX)
        self.assertIsNone(result.json["restore"])
        self.assertIsNone(result.json["restore_token"])
        self.assert_verification_preserved(original)

    def test_skip_restoration_preserves_verified_status_and_timestamp(self):
        confirmed = self.confirm_test("correct", "spegni Studio", before="on", after="off")
        original = self.verification()
        self.assertEqual(original["status"], aa.VERIFIED)
        self.assertEqual(confirmed["restore"], "accendere")
        preview = self.preview_restore(confirmed["restore_token"])
        self.assertEqual(preview["command"], "accendi Studio")
        skipped = self.post("/test/skip", {"token": preview["token"]})
        self.assertEqual(skipped.status_code, 200, skipped.json)
        self.assertEqual(skipped.json["status"], aa.VERIFIED)
        self.assert_verification_preserved(original)
        self.assertEqual(self.post("/test/run", {"token": preview["token"], "consent": True}).status_code, 409)
        self.hass.call_service.assert_awaited_once()

    def test_restore_cannot_dispatch_after_device_state_changes(self):
        confirmed = self.confirm_test("correct")
        original = self.verification()
        preview = self.preview_restore(confirmed["restore_token"])
        self.hass.observed_states.side_effect = [{"light.studio": "off"}]
        run = self.post("/test/run", {"token": preview["token"], "consent": True})
        self.assertEqual(run.status_code, 409, run.json)
        self.hass.call_service.assert_awaited_once()
        self.assert_verification_preserved(original)

    def test_restore_preview_rejects_changed_target_aliases(self):
        confirmed = self.confirm_test("correct")
        self.fixture.state.hass_info.entities["light.studio"].aliases = ["secondo nome"]
        preview = self.post("/test/preview", {"restore_token": confirmed["restore_token"]})
        self.assertEqual(preview.status_code, 409, preview.json)
        self.hass.call_service.assert_awaited_once()

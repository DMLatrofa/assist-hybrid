from contextlib import redirect_stdout
from dataclasses import replace
from io import StringIO
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import data_backup
from providers import ProviderConfig
import provision
from stt import SttProfile


class SpeechProvisioningTests(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.data = Path(work.name)
        self.path = self.data / "providers.json"
        self.cloud = ProviderConfig.parse({
            "mode": "api",
            "tools": {"kind": "chatgpt", "model": "auto"},
            "chat": {"kind": "api", "endpoint": "https://example.org", "model": "test"},
            "stt": {
                "primary": {"kind": "api", "endpoint": "https://api.openai.com/v1", "model": "test"},
                "fallback": {"kind": "api", "endpoint": "https://api.deepseek.com/v1", "protocol": "deepseek"},
            },
        })
        self.cloud.save(self.path)
        self.seed_models()

    def seed_models(self):
        model = provision.model_dir(self.data)
        model.mkdir()
        (model / "en.enabled").touch()
        for stem, _ in provision.PROMPTS["en"]:
            (model / (stem + ".npy")).touch()
        (self.data / "vosk-en").mkdir()

    def install(self, request="", verify_error=None):
        output = StringIO()
        values = {"HYBRID_SPEECH_MODE": "managed", "WYOMING_STT": "tcp://whisper:10300",
                  "HYBRID_WYOMING_SETUP_ID": request, "INSTALL_ENGLISH_SPEECH": "true"}
        with (patch.dict("os.environ", values, clear=True),
              patch.dict("sys.modules", {"sherpa_onnx": Mock()}),
              patch.object(provision.platform, "machine", return_value="x86_64"),
              patch.object(provision, "verify_model", side_effect=verify_error) as verify,
              patch.object(provision.vosk_worker, "verify"),
              redirect_stdout(output)):
            provision.install(self.data)
        return output.getvalue(), verify.called

    def test_keep_reports_primary_and_fallback_without_provisioning(self):
        saved = self.path.read_bytes()
        output, verified = self.install()
        self.assertIn("Saved speech recognition", output)
        self.assertIn("primary: OpenAI-compatible speech API. Fallback: DeepSeek speech API.", output)
        self.assertFalse(verified)
        self.assertEqual(saved, self.path.read_bytes())

    def test_updating_the_wyoming_address_preserves_the_selected_model(self):
        primary = SttProfile(kind="wyoming", endpoint="tcp://192.168.10.8:10300",
                             model="english-small", timeout=48)
        speech = replace(self.cloud.stt, primary=primary)
        replace(self.cloud, mode="hybrid", stt=speech).save(self.path)
        self.install()
        saved = ProviderConfig.load(self.path).stt
        self.assertEqual(saved.primary, replace(primary, endpoint="tcp://whisper:10300"))
        self.assertEqual(saved.fallback, speech.fallback)

    def test_restore_skips_a_consumed_switch_but_applies_a_new_one(self):
        self.check_restored_switch("a" * 32)

    def test_existing_custom_switch_id_survives_backup_without_exporting_its_text(self):
        self.check_restored_switch("first-switch", legacy=True)

    def check_restored_switch(self, request, legacy=False):
        self.install(request=request)
        marker = self.data / ".wyoming-setup.json"
        if legacy:
            marker.write_text('"first-switch"')
        self.cloud.save(self.path)
        self.assertFalse(self.install(request=request)[1])
        archive = self.data / "settings.zip"
        data_backup.backup(self.data, archive)
        if legacy:
            self.assertNotIn(request.encode(), archive.read_bytes())
        self.data = self.data / "restored"
        self.data.mkdir()
        data_backup.restore(self.data, archive)
        self.path = self.data / "providers.json"
        self.seed_models()

        self.install(request=request)
        self.assertEqual(ProviderConfig.load(self.path), self.cloud)
        self.install(request="b" * 32)
        self.assertEqual(ProviderConfig.load(self.path).stt.primary.kind, "wyoming")

    def test_switch_removes_api_fallback_and_preserves_chat_and_tools(self):
        output, verified = self.install(request="first-switch")
        self.assertTrue(verified)
        profile = ProviderConfig.load(self.path)
        self.assertEqual(profile.mode, "hybrid")
        self.assertEqual(profile.stt.primary.kind, "wyoming")
        self.assertEqual(profile.stt.primary.endpoint, "tcp://whisper:10300")
        self.assertIsNone(profile.stt.fallback)
        self.assertEqual(profile.tools, self.cloud.tools)
        self.assertEqual(profile.chat, self.cloud.chat)
        self.assertIn("primary: local Wyoming. Fallback: off.", output)

        self.cloud.save(self.path)  # Simulate choosing API again in dashboard Settings.
        output, verified = self.install(request="first-switch")
        self.assertIn("primary: OpenAI-compatible speech API", output)
        self.assertFalse(verified)
        self.assertEqual(ProviderConfig.load(self.path), self.cloud)
        self.install(request="second-switch")
        self.assertEqual(ProviderConfig.load(self.path), profile)

    def test_failed_provisioning_preserves_the_saved_routing_and_can_retry(self):
        with self.assertRaisesRegex(ValueError, "Unexpected Parakeet model"):
            self.install(request="pending", verify_error=ValueError("Unexpected Parakeet model"))
        self.assertEqual(ProviderConfig.load(self.path), self.cloud)
        self.install(request="pending")
        self.assertEqual(ProviderConfig.load(self.path).stt.primary.kind, "wyoming")

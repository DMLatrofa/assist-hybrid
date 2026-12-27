from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from providers import ProviderConfig
import provision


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
        self.assertIn("primary: OpenAI-compatible speech API. Fallback: DeepSeek speech API.", output)
        self.assertFalse(verified)
        self.assertEqual(saved, self.path.read_bytes())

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

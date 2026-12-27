from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import setup_web


class SetupTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        (self.root/"cpu.env.example").write_bytes((setup_web.ROOT/"cpu.env.example").read_bytes())
        self.form = dict(ha="http://192.168.10.11:8123", token="sample-ha-token",
                         admin="sample-dashboard-password-32-chars",
                         bind="192.168.10.12", dashboard="15026", bridge="10526", cpus="4", threads="3", memory="8",
                         speech="managed", it="on", en="on", tts_it="10226", tts_en="10227", image="prebuilt",
                         chat="sample-provider-secret", url_chat="https://example.org/v1")
        for name in ("getuid", "getgid"):
            patched = patch.object(setup_web.os, name, return_value=1000)
            patched.start()
            self.addCleanup(patched.stop)

    def test_managed(self):
        setup_web.save(self.root, self.form)
        settings = setup_web.settings(self.root)
        self.assertEqual(settings["COMPOSE_PROFILES"], "voice-it,voice-en")
        self.assertEqual(settings["WYOMING_STT"], "tcp://whisper:10300")
        self.assertEqual(settings["PIPER_EN_IP"], "piper-en")
        self.assertEqual(settings["HYBRID_START_RESTRICTED"], "true")
        for name in ("token", "admin", "chat"):
            self.assertNotIn(self.form[name], setup_web.page(self.root))
            self.assertNotIn(self.form[name], (self.root/"cpu.env").read_text())
        for file in (self.root/".deployment").iterdir():
            self.assertFalse(file.stat().st_mode & 0o077)
        with self.assertRaises(ValueError):
            setup_web.save(self.root, dict(self.form, ha="https://another.example", token=""))
        self.assertEqual(settings, setup_web.settings(self.root))

    def test_discovery_uses_selected_image_and_is_not_restricted(self):
        setup_web.save(self.root, dict(self.form, discovery="on"))
        cfg = setup_web.settings(self.root)
        self.assertEqual(cfg["HYBRID_DISCOVERY"], "true")
        self.assertEqual(cfg["HYBRID_START_RESTRICTED"], "false")
        self.assertEqual(cfg["SCRIPT_AGENT_CPU_IMAGE"], setup_web.IMAGE)
        self.assertIn('value="prebuilt" selected', setup_web.page(self.root))
        setup_web.save(self.root, dict(self.form, discovery="on", image="build"))
        self.assertEqual(setup_web.settings(self.root)["SCRIPT_AGENT_CPU_IMAGE"], "assist-hybrid:live-cpu")
        self.assertIn('value="build" selected', setup_web.page(self.root))

    def test_external_and_text(self):
        form = dict(self.form, speech="external", stt="10.0.0.4", stt_port="10300",
                    piper_en="10.0.0.5", port_en="10200", it="")
        setup_web.save(self.root, form)
        cfg = setup_web.settings(self.root)
        self.assertEqual(cfg["COMPOSE_PROFILES"], "")
        self.assertEqual(cfg["WYOMING_STT"], "tcp://10.0.0.4:10300")
        self.assertEqual(cfg["INSTALL_ITALIAN_SPEECH"], "false")
        setup_web.save(self.root, dict(self.form, speech="text", token="", admin=""))
        self.assertEqual(setup_web.settings(self.root)["INSTALL_ENGLISH_SPEECH"], "false")
        self.assertEqual(setup_web.settings(self.root)["SCRIPT_AGENT_WITH_PARAKEET"], "true")

    def test_validation_precedes_writes(self):
        for changed in (dict(ha="http://8.8.8.8"), dict(bind="0.0.0.0"), dict(threads="2\nX=bad"),
                        dict(bridge="15026"), dict(ha="https://user:pass@home.example"),
                        dict(url_chat="http://example.org"), dict(ha="https://home.example/$SECRET"),
                        dict(en="", it=""), dict(token="")):
            with self.assertRaises(ValueError):
                setup_web.save(self.root, dict(self.form, **changed))
            self.assertFalse((self.root/"cpu.env").exists())

    def test_dashboard_password_minimum(self):
        for length in (16, 31):
            with self.assertRaisesRegex(ValueError, "at least 32 ASCII characters"):
                setup_web.save(self.root, dict(self.form, admin="x" * length))
            self.assertFalse((self.root / ".deployment").exists())
        setup_web.save(self.root, dict(self.form, admin="x" * 32))
        self.assertIn("32+ characters", setup_web.page(self.root))
        admin_file = self.root / ".deployment" / "admin-token"
        admin_file.write_text("x" * 31 + "\n")
        with self.assertRaisesRegex(ValueError, "Replace the saved dashboard password"):
            setup_web.save(self.root, dict(self.form, admin=""))
        setup_web.save(self.root, dict(self.form, admin="x" * 32))
        setup_web.save(self.root, dict(self.form, admin=""))
        self.assertEqual(admin_file.read_text(), "x" * 32 + "\n")

    def test_explicit_wyoming_switch_requires_voice_services(self):
        form = dict(self.form, image="build", speech_routing="wyoming")
        with self.assertRaisesRegex(ValueError, "managed or external voice services"):
            setup_web.save(self.root, dict(form, speech="text"))
        self.assertFalse((self.root / "cpu.env").exists())
        setup_web.save(self.root, form)
        self.assertRegex(setup_web.settings(self.root)["HYBRID_WYOMING_SETUP_ID"], r"^[0-9a-f]{32}$")
        setup_web.save(self.root, dict(form, speech_routing="keep"))
        self.assertNotIn("HYBRID_WYOMING_SETUP_ID", setup_web.settings(self.root))
        self.assertIn("leaves any speech APIs active", setup_web.page(self.root))

    def test_chatgpt_bootstrap_and_mounted_stt_keys(self):
        import json
        setup_web.save(self.root, dict(self.form, image="build", speech="text", chatgpt="on",
            stt_openai="example-primary",
            stt_deepseek="example-fallback"))
        cfg = setup_web.settings(self.root)
        self.assertEqual(cfg["HYBRID_START_CHATGPT"], "true")
        self.assertEqual(cfg["COMPOSE_PROFILES"], "")
        self.assertEqual(cfg["SCRIPT_AGENT_WITH_PARAKEET"], "false")
        keys = json.loads((self.root/".deployment/provider-credentials.json").read_text())
        self.assertEqual(keys["stt_openai"]["endpoint"], "https://api.openai.com/v1")
        self.assertEqual(keys["stt_deepseek"]["endpoint"], "https://api.deepseek.com/v1")
        self.assertNotIn("example-primary", setup_web.page(self.root))
        self.assertNotIn("example-fallback", str(cfg))

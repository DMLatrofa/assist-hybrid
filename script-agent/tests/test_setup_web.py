import json
import os
from pathlib import Path
import subprocess
import sys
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

    def test_published_image_accepts_chatgpt_and_independent_speech_keys(self):
        setup_web.save(self.root, dict(self.form, chatgpt="on", speech="text",
                                      stt_openai="fixture-one", stt_deepseek="fixture-two"))
        cfg = setup_web.settings(self.root)
        self.assertEqual(cfg["SCRIPT_AGENT_CPU_IMAGE"], setup_web.IMAGE)
        self.assertEqual(cfg["HYBRID_START_CHATGPT"], "true")
        self.assertFalse(cfg["COMPOSE_PROFILES"])
        credentials = self.root/".deployment/provider-credentials.json"
        saved = credentials.read_bytes()
        self.assertEqual(json.loads(saved)["stt_openai"]["api_key"], "fixture-one")
        self.assertEqual(json.loads(saved)["stt_deepseek"]["api_key"], "fixture-two")
        # Switch the first-start choice back to Gemma while keeping API keys.
        setup_web.save(self.root, dict(self.form, token="", admin="", stt_openai="", stt_deepseek=""))
        self.assertEqual(setup_web.settings(self.root)["HYBRID_START_CHATGPT"], "false")
        self.assertEqual(credentials.read_bytes(), saved)
        for key in ("fixture-one", "fixture-two"):
            self.assertNotIn(key, setup_web.page(self.root))
            self.assertNotIn(key, (self.root/"cpu.env").read_text())

    def test_published_image_still_requires_matching_file_ownership(self):
        with patch.object(setup_web.os, "getuid", return_value=1001):
            with self.assertRaisesRegex(ValueError, "Build locally"):
                setup_web.save(self.root, dict(self.form, chatgpt="on"))
        self.assertFalse((self.root/".deployment").exists())

    def test_speech_key_whitespace_cannot_replace_a_working_credential(self):
        form = dict(self.form, image="build", stt_openai="saved", stt_deepseek="saved")
        setup_web.save(self.root, form)
        path = self.root / ".deployment/provider-credentials.json"
        saved = path.read_bytes()
        for field, value in (("stt_openai", "  "), ("stt_deepseek", "pasted-key "),
                             ("stt_primary", "  "), ("stt_fallback", " padded")):
            with self.subTest(field=field):
                with self.assertRaisesRegex(ValueError, "speech API key"):
                    setup_web.save(self.root, {**form, field: value, "url_" + field: "https://api.openai.com/v1"})
                self.assertEqual(path.read_bytes(), saved)


class PublishedImageTests(unittest.TestCase):
    def launch(self, primary, fallback=None, keys=None, *, image=setup_web.IMAGE, supports_plan=False):
        # Run the launcher and its preflight offline, mapping the container's /data to a fixture.
        commands = r'''
docker() {
    case "$*" in
        "image inspect "*) return 0 ;;
        *" config --images "*) echo "$IMAGE" ;;
        *" run "*) code="${!#}"; "$PYTHON" -c "${code//\/data\//.\/}" ;;
        *" up "*) echo started ;;
        *) exit 90 ;;
    esac
}
source "$LAUNCHER"
'''
        with tempfile.TemporaryDirectory() as work:
            data = Path(work) / "script-agent"
            data.mkdir()
            if supports_plan:
                # The standalone image runs in /usr/src alongside its Python modules.
                (data / "chatgpt_plan.py").touch()
            (data / "cpu.env").touch()
            (data / "keys.json").write_text(json.dumps(keys or {}))
            (data / "providers.json").write_text(json.dumps({
                "mode": "hybrid", "stt": {"primary": primary, "fallback": fallback},
            }))
            env = dict(PATH=os.environ["PATH"], PYTHON=sys.executable, IMAGE=image,
                       PYTHONPATH=str(setup_web.ROOT / "src"), PYTHONDONTWRITEBYTECODE="1",
                       SCRIPT_AGENT_PROVIDER_SECRETS_FILE="keys.json",
                       LAUNCHER=str(setup_web.ROOT.parent / "hybrid"))
            return subprocess.run(["bash", "-c", commands, "hybrid", "up"], cwd=work, env=env,
                                  text=True, capture_output=True, timeout=10)

    def test_published_aliases_only_enforce_downgrade_rules_on_legacy_images(self):
        primary = dict(kind="api", endpoint="https://api.openai.com/v1", model="gpt-transcribe")
        published = "ghcr.io/dmlatrofa/assist-hybrid"
        for image in (published, published + ":latest", published + ":v1.1.0", published + "@sha256:" + "1" * 64):
            with self.subTest(image=image):
                old = self.launch(primary, image=image)
                self.assertEqual(old.returncode, 1, old)
                self.assertIn("speech API key", old.stderr)
                self.assertNotIn("started", old.stdout)
                new = self.launch(primary, image=image, supports_plan=True)
                self.assertEqual(new.returncode, 0, new)
                self.assertIn("started", new.stdout)

    def test_downgrade_requires_effective_keys_for_both_official_speech_roles(self):
        primary = dict(kind="api", endpoint="https://api.openai.com/v1", model="test", api_key="old")
        fallback = dict(kind="api", endpoint="https://api.deepseek.com/v1/tools/asr", protocol="deepseek")
        keys = {"stt_primary": dict(endpoint=primary["endpoint"], api_key="mounted")}
        for role, result in (("primary", self.launch(primary)), ("fallback", self.launch(primary, fallback, keys))):
            with self.subTest(role=role):
                self.assertEqual(result.returncode, 1, result)
                self.assertIn("speech API key", result.stderr)
                self.assertNotIn("started", result.stdout)
        keys["stt_fallback"] = dict(endpoint=fallback["endpoint"], api_key="mounted")
        result = self.launch(primary, fallback, keys)
        self.assertEqual(result.returncode, 0, result)
        keys["stt_primary"]["api_key"] = " padded"
        self.assertEqual(self.launch(primary, fallback, keys).returncode, 1)
        self.assertIn("started", result.stdout)

    def test_downgrade_allows_a_keyless_custom_speech_service(self):
        result = self.launch(dict(kind="api", endpoint="https://asr.example/v1", model="custom"))
        self.assertEqual(result.returncode, 0, result)
        self.assertIn("started", result.stdout)

"""Private reference script settings stay local and fail closed."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import data_backup
import script_bindings as bindings


class BindingTests(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)
        self.file = self.root / bindings.FILE
        self.values = dict(bindings.DEFAULTS, kitchen="light.ceiling", second_name="musica",
                           second_variant="musika", second_short="musi")

    def test_example_and_invalid_configuration(self):
        example = Path(__file__).parents[1] / "script-bindings.example.json"
        self.assertEqual(bindings.load(example), bindings.DEFAULTS)
        self.assertEqual(bindings.load(self.file), bindings.DEFAULTS)
        for override in ({"kitchen": "switch.ceiling"}, {"second_name": ".*"},
                         {"office": "light.ceiling"}, {"unknown": "name"}, {"office_script": "../x"}):
            self.file.write_text(json.dumps({**self.values, **override}))
            with self.assertRaises(ValueError):
                bindings.load(self.file)
        for value in ("{}", '{"key":1,"key":2}', "x" * (bindings.LIMIT + 1)):
            self.file.write_text(value)
            with self.assertRaises(ValueError):
                bindings.load(self.file)
        self.file.unlink()
        self.file.symlink_to(example)
        with self.assertRaises(ValueError):
            bindings.load(self.file)

    def test_binding_roundtrip_and_startup(self):
        self.file.write_text(json.dumps(self.values))
        archive = self.root / "backup.zip"
        data_backup.backup(self.root, archive)
        restored = self.root / "restored"
        restored.mkdir()
        data_backup.restore(restored, archive)
        self.assertEqual(bindings.load(restored / bindings.FILE), self.values)
        env = dict(os.environ, SCRIPT_AGENT_OVERRIDES=str(restored / "overrides.yaml"))
        subprocess.run([sys.executable, "-B", "-c", """
import named_devices, room_heating, vosk_shadow
assert named_devices._MAIN_LIGHTS["cucina"][3] == "light.ceiling"
assert "studio_musica" in room_heating.ROOMS
assert vosk_shadow._supports("spegni studio musica", "spegni in studio musika", [])
assert not vosk_shadow._supports("spegni studio musica", "spegni studio", [])
"""], env=env, check=True)

    def test_bad_settings_cannot_enter_backup(self):
        self.file.write_text("{}")
        with self.assertRaises(ValueError):
            data_backup.backup(self.root, self.root / "bad.zip")

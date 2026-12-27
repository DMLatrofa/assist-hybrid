import json
import os
import stat
import subprocess
import sys
import tempfile
import unittest
import warnings
from pathlib import Path
from zipfile import ZipFile, ZipInfo

from providers import ProviderConfig


BACKUP = Path(__file__).parents[1] / "data_backup.py"
SECRET = "legacy-provider-key-for-test-only"


class DataBackupTests(unittest.TestCase):
    def setUp(self):
        private_dir = tempfile.TemporaryDirectory()
        self.addCleanup(private_dir.cleanup)
        self.root = Path(private_dir.name)
        self.source = self.root / "source"
        self.source.mkdir()
        self.archive = self.root / "backup.zip"
        self.destination = self.root / "restored"
        self.destination.mkdir()

    def run_tool(self, command, *, ok=True):
        data_dir = self.source if command == "backup" else self.destination
        result = subprocess.run(
            [sys.executable, str(BACKUP), command, str(data_dir), str(self.archive)],
            text=True,
            capture_output=True,
            check=False,
        )
        self.assertEqual(result.returncode == 0, ok, result.stderr)
        self.assertNotIn(SECRET, result.stderr + result.stdout)
        return result

    def test_round_trip_preserves_configuration_and_excludes_secrets_and_volatile_data(self):
        providers = {
            "mode": "hybrid",
            "tools": {"kind": "gemma"},
            "chat": {
                "kind": "api",
                "model": "deepseek-test",
                "endpoint": "https://api.deepseek.com/v1",
                "api_key": SECRET,
            },
            "stt": {
                "primary": {"kind": "wyoming", "endpoint": "tcp://whisper:10300"},
                "fallback": {
                    "kind": "api",
                    "model": "deepseek-test",
                    "endpoint": "https://api.deepseek.com/v1",
                    "api_key": SECRET,
                },
            },
            "deepseek_home_context": True,
            "extended_history": True,
        }
        inputs = {
            "overrides.yaml": b"alias_verifications: {}\n",
            "alias-chat.json": b'["entity:light.desk"]\n',
            "instructions/AGENT.md": b"Instructions for the assistant\n",
            "instructions/skills/music.md": b"Instructions for queries about music\n",
        }
        private_or_volatile = (
            "hass-token", "admin-token", "provider-credentials.json", "chatgpt-session.json", "cpu.env",
            "llama_state.bin", "cache/file", "sample.wav", "state/audio.pcm",
            "parakeet-it/enabled", "parakeet-it/italiano.npy",
            "instructions/.edit-token", "instructions/skills/recording.wav",
        )
        for name, value in {**inputs, **dict.fromkeys(private_or_volatile, SECRET.encode())}.items():
            path = self.source / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(value)
        source_profiles = self.source / "providers.json"
        source_profiles.write_text(json.dumps(providers))
        self.run_tool("backup")
        self.assertEqual(stat.S_IMODE(self.archive.stat().st_mode), 0o600)
        with ZipFile(self.archive) as snapshot:
            self.assertEqual(set(snapshot.namelist()), inputs.keys() | {"providers.json"})
            for name in snapshot.namelist():
                self.assertNotIn(SECRET.encode(), snapshot.read(name))
        self.run_tool("restore")
        for name, value in inputs.items():
            output = self.destination / name
            self.assertEqual(output.read_bytes(), value)
            self.assertEqual(stat.S_IMODE(output.stat().st_mode), 0o600)
        restored = ProviderConfig.load(self.destination / "providers.json")
        self.assertEqual(restored, ProviderConfig.parse(providers).with_file_credentials({}))
        self.assertIn(SECRET, source_profiles.read_text())
        self.assertEqual(stat.S_IMODE((self.destination / "instructions").stat().st_mode), 0o700)

    def test_missing_policy_is_restored_closed(self):
        self.run_tool("backup")
        self.run_tool("restore")
        self.assertEqual(json.loads((self.destination / "alias-chat.json").read_text()), [])

    def test_it_never_replaces_archive_or_populated_destination(self):
        self.run_tool("backup")
        original = self.archive.read_bytes()
        self.run_tool("backup", ok=False)
        self.assertEqual(self.archive.read_bytes(), original)
        existing = self.destination / "keep"
        existing.write_text("untouched")
        self.run_tool("restore", ok=False)
        self.assertEqual(list(self.destination.iterdir()), [existing])
        self.assertEqual(existing.read_text(), "untouched")

    def test_source_links_never_archive_their_target(self):
        external = self.root / "external"
        external.write_text(SECRET)
        for link in (os.symlink, os.link):
            with self.subTest(link=link.__name__):
                suspect = self.source / "overrides.yaml"
                link(external, suspect)
                self.run_tool("backup", ok=False)
                self.assertFalse(self.archive.exists())
                suspect.unlink()

    def test_unexpected_and_unsafe_archive_members_leave_an_empty_destination(self):
        self.run_tool("backup")
        original = self.archive.read_bytes()
        link = ZipInfo("overrides.yaml")
        link.create_system = 3
        link.external_attr = (stat.S_IFLNK | 0o777) << 16
        for member in ("../outside", "/tmp/script-agent-restore", "admin-token",
                       "instructions/../providers.json", "alias-chat.json", link):
            with self.subTest(member=member):
                self.archive.write_bytes(original)
                with warnings.catch_warnings(), ZipFile(self.archive, mode="a") as snapshot:
                    warnings.simplefilter("ignore", UserWarning)
                    snapshot.writestr(member, SECRET)
                self.run_tool("restore", ok=False)
                self.assertEqual(list(self.destination.iterdir()), [])
                self.assertFalse((self.root / "outside").exists())

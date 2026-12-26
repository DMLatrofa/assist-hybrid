import tempfile
import unittest
from pathlib import Path

from hass_api import Tool
from overrides import load, save


class Phase2OverridesTests(unittest.TestCase):
    def test_action_and_device_alias_configuration_round_trips(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "overrides.yaml"
            path.write_text("""
scripts:
  actions:
    custom_light:
      on: {turn_on: true}
      off: {turn_on: false}
      set: {turn_on: true}
names:
  device:
    device-1: [Scrivania]
""", encoding="utf-8")
            config = load(path)
            tool = Tool(name="custom_light", tool={})
            config.scripts.configure_actions([tool])
            self.assertEqual(tool.intent_actions["off"], {"turn_on": False})
            self.assertEqual(config.names.device, {"device-1": ["Scrivania"]})
            save(path, config)
            restored = load(path)
            self.assertEqual(restored.scripts.actions, config.scripts.actions)
            self.assertEqual(restored.names.device, config.names.device)

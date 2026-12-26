"""Installer-only calibration never uses household audio."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import AsyncMock, Mock, patch

import numpy as np
from italian_stt import Disagreement, PROMPTS
import provision


class PromptCalibrationTests(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.stage = Path(work.name)
        self.model = self.stage / "model"

    def test_rejects_missing_disputed_and_wrong_text_then_checks_every_sample(self):
        phrase = "accendi la luce della cucina"
        decoders = [Mock(return_value=bad) for bad in (None, Disagreement((phrase, "")),
                    "Spegni la luce della cucina.", "Accendi la luce della cucina.")]
        with patch.object(provision, "_build_decoder", side_effect=decoders), patch.object(
                provision, "synthesize", AsyncMock(return_value=np.full(9000, .4, dtype="f"))):
            provision.calibrate(self.stage, "it", self.model, "127.0.0.1", 10200)
        self.assertEqual([d.call_count for d in decoders], [1, 1, 1, 4])
        self.assertEqual({p.name for p in self.stage.iterdir()}, {k+".npy" for k, _ in PROMPTS["it"]})

    def test_bounded_failure_does_not_replace_installed_prompts(self):
        with patch.object(provision, "_build_decoder", return_value=Mock(return_value="")) as attempt, patch.object(
                provision, "synthesize", AsyncMock(return_value=np.full(9000, .4, dtype="f"))):
            with self.assertRaisesRegex(ValueError, "Unable to validate en"):
                provision.calibrate(self.stage, "en", self.model, "127.0.0.1", 10200)
        self.assertEqual(attempt.call_count, 6)
        self.assertFalse(self.model.exists())

    def test_external_piper_does_not_receive_calibration_requests(self):
        with patch.dict("os.environ", HYBRID_SPEECH_MODE="external", PIPER_IP="192.168.10.8"), patch.object(
                provision, "write_prompts") as write, patch.object(provision, "calibrate") as validate:
            provision.prompts(self.stage, "it", self.model)
        write.assert_called_once()
        validate.assert_not_called()

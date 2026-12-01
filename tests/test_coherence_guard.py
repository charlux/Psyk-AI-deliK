# tests/test_coherence_guard.py
# Tests de logique : n'exigent ni torch, ni numpy, ni sentence-transformers.
import unittest

from psychaidelique.reward_model import (
    RLEFRewardModel,
    RLEFRewardOutput,
    check_coherence_measured,
)


class TestMeasuresCoherence(unittest.TestCase):
    def test_inference_only_does_not_measure_coherence(self):
        self.assertFalse(RLEFRewardModel(inference_only=True).measures_coherence)

    def test_default_mode_does_not_measure_coherence(self):
        # inference_only vaut True par défaut, même avec un modèle fourni.
        rm = RLEFRewardModel(hf_model=object(), tokenizer=object())
        self.assertFalse(rm.measures_coherence)

    def test_model_and_not_inference_only_measures_coherence(self):
        rm = RLEFRewardModel(hf_model=object(), tokenizer=object(), inference_only=False)
        self.assertTrue(rm.measures_coherence)

    def test_not_inference_only_without_model_does_not_measure(self):
        self.assertFalse(RLEFRewardModel(inference_only=False).measures_coherence)


class TestCheckCoherenceMeasured(unittest.TestCase):
    def setUp(self):
        self.unmeasured = RLEFRewardModel(inference_only=True)
        self.measured = RLEFRewardModel(hf_model=object(), tokenizer=object(), inference_only=False)

    def test_refuses_by_default_when_unmeasured(self):
        with self.assertRaises(RuntimeError) as ctx:
            check_coherence_measured(self.unmeasured)
        self.assertIn("--allow-unmeasured-coherence", str(ctx.exception))

    def test_can_be_overridden_knowingly(self):
        self.assertFalse(check_coherence_measured(self.unmeasured, allow_unmeasured=True))

    def test_passes_when_measured(self):
        self.assertTrue(check_coherence_measured(self.measured))


class TestRewardOutputFlag(unittest.TestCase):
    def test_crs_not_measured_by_default(self):
        out = RLEFRewardOutput(reward_score=0.1)
        self.assertFalse(out.crs_measured)
        self.assertIn("not measured", out.summary())

    def test_summary_shows_crs_when_present(self):
        out = RLEFRewardOutput(reward_score=0.1, crs={"CRS": 0.87}, crs_measured=True)
        self.assertIn("0.87", out.summary())


if __name__ == "__main__":
    unittest.main()

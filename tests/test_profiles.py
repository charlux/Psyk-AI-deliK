# tests/test_profiles.py
# Tests de logique : n'exigent ni torch, ni numpy, ni sentence-transformers.
import unittest

from psychaidelique.profiles import PsychedelicLibrary
from psychaidelique.reward_model import (
    PROFILE_WEIGHTS,
    RLEFRewardModel,
    resolve_profile,
)


class TestProfilesLibrary(unittest.TestCase):
    def setUp(self):
        self.lib = PsychedelicLibrary()

    def test_case_insensitive(self):
        upper = self.lib.get_dose_response("DMT", 1.0)
        lower = self.lib.get_dose_response("dmt", 1.0)
        self.assertEqual(upper, lower)
        self.assertEqual(upper["substance"], "dmt")
        self.assertAlmostEqual(upper["current_entropy"], 4.0)

    def test_whitespace_ignored(self):
        self.assertEqual(self.lib.resolve("  LSD "), "lsd")

    def test_unknown_substance_raises_instead_of_falling_back_to_lsd(self):
        with self.assertRaises(ValueError) as ctx:
            self.lib.get_dose_response("ketamine", 0.5)
        self.assertIn("ketamine", str(ctx.exception))

    def test_non_string_substance_raises(self):
        with self.assertRaises(ValueError):
            self.lib.resolve(None)

    def test_sober_is_a_real_control(self):
        # Quelle que soit la dose, le contrôle sobre ne module rien.
        for dose in (0.0, 0.5, 1.0):
            res = self.lib.get_dose_response("sober", dose)
            self.assertEqual(res["substance"], "sober")
            self.assertEqual(res["current_entropy"], 1.0)
            self.assertEqual(res["current_bridge"], 0.0)

    def test_sober_differs_from_lsd_at_same_dose(self):
        # Ancien bug : "sober" retombait sur LSD (entropie 1.6 à dose 0.5).
        sober = self.lib.get_dose_response("sober", 0.5)["current_entropy"]
        lsd = self.lib.get_dose_response("lsd", 0.5)["current_entropy"]
        self.assertNotEqual(sober, lsd)

    def test_every_library_profile_has_reward_weights(self):
        # Chaque substance proposée par la bibliothèque doit avoir des poids RLEF,
        # sinon evaluate_output() échoue (ou, avant correctif, était faussé).
        missing = [s for s in self.lib.list_substances() if s not in PROFILE_WEIGHTS]
        self.assertEqual(missing, [])


class TestRewardProfileResolution(unittest.TestCase):
    def test_resolve_profile_normalises(self):
        self.assertEqual(resolve_profile("DMT"), "dmt")
        self.assertEqual(resolve_profile(" Sober "), "sober")

    def test_resolve_profile_unknown_raises(self):
        with self.assertRaises(ValueError):
            resolve_profile("ketamine")

    def test_calculate_reward_rejects_unknown_profile_before_any_heavy_import(self):
        rm = RLEFRewardModel(inference_only=True)
        with self.assertRaises(ValueError):
            rm.calculate_reward("p", "texte psychédélique", "texte de base", profile="ketamine")


if __name__ == "__main__":
    unittest.main()

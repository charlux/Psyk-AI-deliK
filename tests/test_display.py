# tests/test_display.py
# Tests de logique : n'exigent ni torch, ni numpy, ni Streamlit.
import unittest

from psychaidelique.display import format_value, summarize_metrics

# Structure réellement renvoyée par PsychedelicWrapper.evaluate_output()
# en mode inférence seule (AE, CLMI et CRS vides).
INFERENCE_ONLY = {
    "reward_score": 0.4123,
    "crs_measured": False,
    "metrics": {
        "PEV": {"cosine_distance": 0.31, "PEV": 0.3875, "raw_cosine_similarity": 0.69},
        "AE": {},
        "CLMI": {},
        "DTS": {"mean_pairwise_distance": 0.2, "DTS": 0.4, "n_ideas": 3},
        "CRS": {},
    },
}


class TestSummarizeMetrics(unittest.TestCase):
    def test_reads_the_keys_the_engine_really_produces(self):
        s = summarize_metrics(INFERENCE_ONLY)
        self.assertAlmostEqual(s["PEV"], 0.3875)
        self.assertAlmostEqual(s["DTS"], 0.4)
        self.assertAlmostEqual(s["reward_score"], 0.4123)

    def test_missing_measures_are_none_not_zero(self):
        # Ancien bug : des clés introuvables donnaient 0.00 affiché comme un résultat.
        s = summarize_metrics(INFERENCE_ONLY)
        for name in ("AE", "CLMI", "CRS"):
            self.assertIsNone(s[name])
        self.assertFalse(s["crs_measured"])

    def test_old_unproduced_keys_are_not_used(self):
        legacy = {"reward_score": 8.0, "metrics": {"escape_velocity": 7.9, "divergent_thinking": 5.0}}
        s = summarize_metrics(legacy)
        self.assertIsNone(s["PEV"])
        self.assertIsNone(s["DTS"])

    def test_full_measures(self):
        data = {
            "reward_score": 0.5,
            "crs_measured": True,
            "metrics": {
                "PEV": {"PEV": 0.5},
                "AE": {"mean_AE": 2.1},
                "CLMI": {"mean_CLMI": 0.7},
                "DTS": {"DTS": 0.6},
                "CRS": {"CRS": 0.9, "perplexity": 12.3},
            },
        }
        s = summarize_metrics(data)
        self.assertAlmostEqual(s["AE"], 2.1)
        self.assertAlmostEqual(s["CLMI"], 0.7)
        self.assertAlmostEqual(s["CRS"], 0.9)
        self.assertTrue(s["crs_measured"])

    def test_unusable_input_gives_no_values(self):
        for bad in (None, 3.2, "texte", [], {}):
            s = summarize_metrics(bad)
            self.assertTrue(all(s[k] is None for k in ("reward_score", "PEV", "DTS", "AE", "CLMI", "CRS")))
            self.assertFalse(s["crs_measured"])

    def test_booleans_are_not_numbers(self):
        s = summarize_metrics({"metrics": {"PEV": {"PEV": True}}})
        self.assertIsNone(s["PEV"])


class TestFormatValue(unittest.TestCase):
    def test_none_is_na(self):
        self.assertEqual(format_value(None), "n/a")

    def test_a_real_zero_stays_a_zero(self):
        self.assertEqual(format_value(0.0), "0.00")

    def test_digits(self):
        self.assertEqual(format_value(0.41234, 3), "0.412")


if __name__ == "__main__":
    unittest.main()

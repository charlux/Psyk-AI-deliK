"""Sober est l'étalon : le flux de référence est généré exactement comme un run « sober ».

Aucun modèle, ni torch, ni ollama : le backend Ollama est remplacé par un faux qui
enregistre la température demandée. Le module torch et `attention` sont stubbés
uniquement le temps d'importer le wrapper.
"""
import sys
import types
import unittest
from unittest import mock

sys.path.insert(0, __file__.rsplit("/tests/", 1)[0])


def _import_wrapper():
    attention = types.ModuleType("psychaidelique.attention")
    attention.PsychedelicAttention = object
    stubs = {"torch": types.ModuleType("torch"), "psychaidelique.attention": attention}
    with mock.patch.dict(sys.modules, stubs):
        sys.modules.pop("psychaidelique.wrapper", None)
        import psychaidelique.wrapper as wrapper_module
    return wrapper_module


class _FakeOllama:
    def __init__(self):
        self.temperatures = []

    def generate(self, model, prompt, options):
        self.temperatures.append(options["temperature"])
        return {"response": "texte"}


def _make_wrapper(temperature_base=None):
    module = _import_wrapper()
    from psychaidelique.config import CONFIG
    from psychaidelique.profiles import PsychedelicLibrary

    w = module.PsychedelicWrapper.__new__(module.PsychedelicWrapper)
    w.backend = "ollama"
    w.model_name = "faux-modele"
    w.config = dict(CONFIG)
    if temperature_base is not None:
        w.config["temperature_base"] = temperature_base
    w.library = PsychedelicLibrary()
    w.current_state = {"substance": "sober", "dose": 0.0, "current_entropy": 1.0}
    w._ollama = _FakeOllama()
    return w


class TestSoberIsTheStandard(unittest.TestCase):
    def setUp(self):
        self.out = mock.patch("builtins.print")
        self.out.start()
        self.addCleanup(self.out.stop)

    def test_default_base_temperature_is_one(self):
        from psychaidelique.config import CONFIG
        self.assertEqual(CONFIG["temperature_base"], 1.0)

    def test_sober_samples_at_temperature_one(self):
        w = _make_wrapper()
        w.set_consciousness("sober", 1.0)
        w.generate("question")
        self.assertEqual(w._ollama.temperatures, [1.0])

    def test_reference_is_generated_like_sober(self):
        w = _make_wrapper()
        w.set_consciousness("sober", 1.0)
        w.generate("question")
        w.generate_baseline("question")
        self.assertEqual(w._ollama.temperatures[0], w._ollama.temperatures[1])

    def test_reference_follows_configured_base_temperature(self):
        # Même avec une autre température de base, la référence reste égale à sober.
        w = _make_wrapper(temperature_base=0.5)
        w.set_consciousness("sober", 1.0)
        w.generate("question")
        w.generate_baseline("question")
        self.assertEqual(w._ollama.temperatures, [0.5, 0.5])

    def test_reference_ignores_the_active_profile(self):
        w = _make_wrapper()
        w.set_consciousness("lsd", 1.0)
        w.generate_baseline("question")
        self.assertEqual(w._ollama.temperatures, [1.0])

    def test_profile_temperature_is_base_times_entropy(self):
        w = _make_wrapper()
        w.set_consciousness("lsd", 1.0)
        w.generate("question")
        self.assertAlmostEqual(w._ollama.temperatures[0], 2.2)

    def test_dose_zero_gives_the_reference_temperature(self):
        w = _make_wrapper()
        w.set_consciousness("dmt", 0.0)
        w.generate("question")
        w.generate_baseline("question")
        self.assertEqual(w._ollama.temperatures[0], w._ollama.temperatures[1])

    def test_reference_restores_the_state(self):
        w = _make_wrapper()
        w.set_consciousness("lsd", 0.5)
        before = dict(w.current_state)
        w.generate_baseline("question")
        self.assertEqual(w.current_state, before)

    def test_reference_restores_the_state_on_error(self):
        w = _make_wrapper()
        w.set_consciousness("lsd", 0.5)
        before = dict(w.current_state)
        w._ollama.generate = mock.Mock(side_effect=RuntimeError("boom"))
        with self.assertRaises(RuntimeError):
            w.generate_baseline("question")
        self.assertEqual(w.current_state, before)


if __name__ == "__main__":
    unittest.main()

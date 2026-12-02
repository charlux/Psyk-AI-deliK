"""Sober est l'étalon : le flux de référence est généré exactement comme un run « sober ».

Aucun modèle, ni torch, ni ollama : le backend Ollama est remplacé par un faux qui
enregistre la température demandée. Le module torch et `attention` sont stubbés
uniquement le temps d'importer le wrapper.
"""
import contextlib
import sys
import types
import unittest
from unittest import mock

sys.path.insert(0, __file__.rsplit("/tests/", 1)[0])


def _import_wrapper():
    attention = types.ModuleType("psychaidelique.attention")
    attention.PsychedelicAttention = object
    torch_stub = types.ModuleType("torch")
    torch_stub.no_grad = contextlib.nullcontext  # utilisé par la branche Hugging Face
    stubs = {"torch": torch_stub, "psychaidelique.attention": attention}
    with mock.patch.dict(sys.modules, stubs):
        sys.modules.pop("psychaidelique.wrapper", None)
        import psychaidelique.wrapper as wrapper_module
    return wrapper_module


class _FakeOllama:
    def __init__(self):
        self.options = []

    @property
    def temperatures(self):
        return [o["temperature"] for o in self.options]

    def generate(self, model, prompt, options):
        self.options.append(dict(options))
        return {"response": "texte"}


class _Enc(dict):
    """Faux résultat du tokenizer : `**enc`, `.to()` et `.input_ids.shape[1]`."""

    def __init__(self):
        super().__init__(input_ids="ids", attention_mask="mask")
        self.input_ids = types.SimpleNamespace(shape=(1, 3))

    def to(self, device):
        return self


class _FakeTokenizer:
    def __call__(self, prompt, return_tensors=None):
        return _Enc()

    def decode(self, ids, skip_special_tokens=True):
        return "texte"


class _FakeSequences:
    def __getitem__(self, key):
        return [["tok"]]


class _FakeHFModel:
    def __init__(self):
        self.calls = []

    def generate(self, **kwargs):
        self.calls.append(kwargs)
        return types.SimpleNamespace(
            sequences=_FakeSequences(), get=lambda name, default=None: None
        )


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


def _make_hf_wrapper():
    w = _make_wrapper()
    w.backend = "huggingface"
    w.device = "cpu"
    w._tokenizer = _FakeTokenizer()
    w._hf_model = _FakeHFModel()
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

    def test_profile_temperature_uses_the_gain(self):
        # T = base x (1 + gain x (entropie - 1)) : LSD, entropie 2.2, gain 0.5 -> 1.6
        w = _make_wrapper()
        w.set_consciousness("lsd", 1.0)
        w.generate("question")
        self.assertAlmostEqual(w._ollama.temperatures[0], 1.6)

    def test_default_gain_and_expected_temperatures_at_full_dose(self):
        from psychaidelique.config import CONFIG
        self.assertEqual(CONFIG["temperature_gain"], 0.5)
        expected = {"sober": 1.0, "mescaline": 1.4, "psilocybin": 1.5,
                    "lsd": 1.6, "ayahuasca": 1.75, "dmt": 2.5}
        w = _make_wrapper()
        for substance, temp in expected.items():
            w.set_consciousness(substance, 1.0)
            w.generate("question")
            self.assertAlmostEqual(w._ollama.temperatures[-1], temp, msg=substance)

    def test_sober_stays_at_base_whatever_the_gain(self):
        for gain in (0.0, 0.5, 1.0, 3.0):
            w = _make_wrapper()
            w.config["temperature_gain"] = gain
            w.set_consciousness("sober", 1.0)
            w.generate("question")
            w.generate_baseline("question")
            self.assertEqual(w._ollama.temperatures, [1.0, 1.0], gain)

    def test_gain_one_gives_temperature_equal_to_entropy(self):
        w = _make_wrapper()
        w.config["temperature_gain"] = 1.0
        w.set_consciousness("dmt", 1.0)
        w.generate("question")
        self.assertAlmostEqual(w._ollama.temperatures[0], 4.0)

    def test_temperature_grows_with_dose_and_keeps_profile_order(self):
        w = _make_wrapper()
        temps = []
        for dose in (0.0, 0.25, 0.5, 0.75, 1.0):
            w.set_consciousness("lsd", dose)
            w.generate("question")
            temps.append(w._ollama.temperatures[-1])
        self.assertEqual(temps, sorted(temps))
        self.assertEqual(temps[0], 1.0)
        order = ["sober", "mescaline", "psilocybin", "lsd", "ayahuasca", "dmt"]
        full = []
        for substance in order:
            w.set_consciousness(substance, 1.0)
            w.generate("question")
            full.append(w._ollama.temperatures[-1])
        self.assertEqual(full, sorted(full))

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


NEUTRAL = {"top_p": 1.0, "top_k": 0, "repeat_penalty": 1.0}


class TestSamplingSettingsAreNeutralAndShared(unittest.TestCase):
    """Seule la température dépend du profil : le reste est neutre et identique pour tous."""

    def setUp(self):
        self.out = mock.patch("builtins.print")
        self.out.start()
        self.addCleanup(self.out.stop)

    def test_config_defaults_are_neutral(self):
        from psychaidelique.config import CONFIG
        for key, value in NEUTRAL.items():
            self.assertEqual(CONFIG[key], value, key)

    def test_ollama_receives_explicit_neutral_settings_for_sober(self):
        w = _make_wrapper()
        w.set_consciousness("sober", 1.0)
        w.generate("question")
        options = w._ollama.options[0]
        for key, value in NEUTRAL.items():
            self.assertEqual(options[key], value, key)

    def test_ollama_settings_are_identical_across_profiles(self):
        w = _make_wrapper()
        for substance in ("sober", "lsd", "dmt"):
            w.set_consciousness(substance, 1.0)
            w.generate("question")
        shared = [{k: o[k] for k in NEUTRAL} for o in w._ollama.options]
        self.assertEqual(shared[0], shared[1])
        self.assertEqual(shared[0], shared[2])

    def test_huggingface_receives_explicit_neutral_settings(self):
        w = _make_hf_wrapper()
        w.set_consciousness("sober", 1.0)
        w.generate("question")
        call = w._hf_model.calls[0]
        self.assertEqual(call["top_p"], 1.0)
        self.assertEqual(call["top_k"], 0)
        self.assertEqual(call["repetition_penalty"], 1.0)
        self.assertEqual(call["temperature"], 1.0)

    def test_huggingface_settings_are_identical_across_profiles(self):
        w = _make_hf_wrapper()
        for substance in ("sober", "dmt"):
            w.set_consciousness(substance, 1.0)
            w.generate("question")
        keys = ("top_p", "top_k", "repetition_penalty")
        first, second = w._hf_model.calls
        self.assertEqual({k: first[k] for k in keys}, {k: second[k] for k in keys})

    def test_settings_come_from_the_config(self):
        w = _make_wrapper()
        w.config.update(top_p=0.9, top_k=40, repeat_penalty=1.1)
        w.generate("question")
        options = w._ollama.options[0]
        self.assertEqual((options["top_p"], options["top_k"], options["repeat_penalty"]), (0.9, 40, 1.1))


if __name__ == "__main__":
    unittest.main()

"""Le périphérique de calcul est détecté automatiquement, sauf demande explicite.

Avant : `app.py` et `experiment_dmt.py` imposaient `device_override="mps"` (GPU des Mac
Apple), ce qui échouerait en mode Hugging Face sur Linux. Aucun modèle ni vrai torch ici :
le module torch est stubbé le temps d'importer le wrapper, puis remplacé par un faux qui
annonce les accélérateurs disponibles.
"""
import contextlib
import pathlib
import sys
import types
import unittest
from unittest import mock

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def _import_wrapper():
    attention = types.ModuleType("psychaidelique.attention")
    attention.PsychedelicAttention = object
    torch_stub = types.ModuleType("torch")
    torch_stub.no_grad = contextlib.nullcontext
    with mock.patch.dict(sys.modules, {"torch": torch_stub, "psychaidelique.attention": attention}):
        sys.modules.pop("psychaidelique.wrapper", None)
        import psychaidelique.wrapper as wrapper_module
    return wrapper_module


def _fake_torch(mps=False, cuda=False):
    return types.SimpleNamespace(
        backends=types.SimpleNamespace(mps=types.SimpleNamespace(is_available=lambda: mps)),
        cuda=types.SimpleNamespace(is_available=lambda: cuda),
    )


class TestDeviceResolution(unittest.TestCase):
    def setUp(self):
        self.module = _import_wrapper()

    def _resolve(self, requested=None, mps=False, cuda=False):
        with mock.patch.object(self.module, "torch", _fake_torch(mps, cuda)):
            return self.module.resolve_device(requested)

    def test_cpu_when_no_accelerator(self):
        self.assertEqual(self._resolve(), "cpu")

    def test_mps_when_available(self):
        self.assertEqual(self._resolve(mps=True), "mps")

    def test_cuda_when_only_cuda_is_available(self):
        self.assertEqual(self._resolve(cuda=True), "cuda")

    def test_mps_comes_before_cuda(self):
        self.assertEqual(self._resolve(mps=True, cuda=True), "mps")

    def test_auto_means_detection(self):
        self.assertEqual(self._resolve("auto"), "cpu")
        self.assertEqual(self._resolve("auto", cuda=True), "cuda")

    def test_explicit_request_wins_over_detection(self):
        self.assertEqual(self._resolve("cpu", mps=True, cuda=True), "cpu")
        self.assertEqual(self._resolve("mps"), "mps")


class TestNothingForcesMps(unittest.TestCase):
    def test_config_default_is_auto(self):
        from psychaidelique.config import CONFIG
        self.assertEqual(CONFIG["device"], "auto")

    def test_entry_points_do_not_force_a_device(self):
        # app.py demande streamlit : on vérifie le texte plutôt que d'importer le module.
        for name in ("app.py", "experiment_dmt.py"):
            source = (ROOT / name).read_text(encoding="utf-8")
            self.assertNotIn("device_override", source, name)
            self.assertNotIn('"mps"', source, name)

    def test_wrapper_init_goes_through_resolve_device(self):
        source = (ROOT / "psychaidelique" / "wrapper.py").read_text(encoding="utf-8")
        self.assertIn('resolve_device(device_override or CONFIG.get("device", "auto"))', source)


if __name__ == "__main__":
    unittest.main()

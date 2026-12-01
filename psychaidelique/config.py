# Configuration souveraine Psyk-AI-deliK
CONFIG = {
    "model_name": "mistral-7b-v0.1",
    "temperature_base": 1.0,  # sober = étalon : température 1.0, distribution native du modèle
    "max_tokens": 512,
    "entropy_threshold": 2.5,
    "device": "mps",
    "layers_to_bridge": [4, 8, 12, 16],
    "scaling_factor": 1.2
}

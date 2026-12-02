# Configuration souveraine Psyk-AI-deliK
CONFIG = {
    "model_name": "mistral-7b-v0.1",
    "temperature_base": 1.0,  # sober = étalon : température 1.0, distribution native du modèle
    # Réglages d'échantillonnage communs à TOUS les profils, sober compris. Valeurs neutres :
    # aucune troncature (top_p 1.0, top_k 0 = désactivé) ni pénalité de répétition (1.0).
    # Seule la température dépend du profil.
    "top_p": 1.0,
    "top_k": 0,
    "repeat_penalty": 1.0,
    "max_tokens": 512,
    "entropy_threshold": 2.5,
    "device": "mps",
    "layers_to_bridge": [4, 8, 12, 16],
    "scaling_factor": 1.2
}

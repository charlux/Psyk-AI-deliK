# Configuration souveraine Psyk-AI-deliK
CONFIG = {
    "model_name": "mistral-7b-v0.1",
    # Température d'échantillonnage = temperature_base × (1 + temperature_gain × (entropie − 1)).
    # Sober (entropie 1.0) reste donc EXACTEMENT à temperature_base, quel que soit le gain :
    # c'est l'étalon (1.0 = distribution native du modèle). Le gain règle l'amplitude des profils.
    # 0.5 par défaut : valeur de démonstration, non calibrée ; elle reproduit à 0.15 près
    # (sauf DMT : 2.5 au lieu de 2.8) les températures effectives de l'ancien réglage
    # (0.7 × entropie). À calibrer sur un vrai modèle (température maximale gardant une CRS acceptable).
    "temperature_base": 1.0,
    "temperature_gain": 0.5,
    # Réglages d'échantillonnage communs à TOUS les profils, sober compris. Valeurs neutres :
    # aucune troncature (top_p 1.0, top_k 0 = désactivé) ni pénalité de répétition (1.0).
    # Seule la température dépend du profil.
    "top_p": 1.0,
    "top_k": 0,
    "repeat_penalty": 1.0,
    "max_tokens": 512,
    "entropy_threshold": 2.5,
    # "auto" : mps (Mac Apple), sinon cuda, sinon cpu. On peut forcer "mps", "cuda" ou "cpu".
    "device": "auto",
    "layers_to_bridge": [4, 8, 12, 16],
    "scaling_factor": 1.2
}

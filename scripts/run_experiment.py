"""
Psyk-AI-deliK - Experimental Execution Script
Orchestrating the dual-phase inference: Expansion & Integration.

STATUT : NON FONCTIONNEL (constat du 2026-11-30).
Ce script importe RLEFConfig, qui n'existe pas dans psychaidelique/config.py ;
il construit PsychedelicWrapper(config) alors que le constructeur attend
model_name_or_path=... ; et il modifie wrapper.params, attribut inexistant.
API réelle : wrapper.set_consciousness(substance, dose), wrapper.generate(prompt),
wrapper.evaluate_output(prompt, generation), wrapper.full_run(prompt).
Le code historique est conservé ci-dessous pour mémoire ; à réécrire sur cette
API quand l'application sera finalisée.
"""

import sys

NON_FONCTIONNEL = (
    "scripts/run_experiment.py est non fonctionnel (RLEFConfig inexistant, "
    "mauvais constructeur, wrapper.params inexistant). "
    "Voir l'en-tête du fichier pour l'API réelle du wrapper."
)

def launch_session():
    # Imports déplacés ici : RLEFConfig n'existe pas, l'import échouerait sinon
    # dès le chargement du fichier.
    import torch
    from psychaidelique.wrapper import PsychedelicWrapper
    from psychaidelique.config import RLEFConfig

    # 1. Configuration de l'expérience
    # Vous pouvez modifier le profil (lsd, dmt, psilocybin) et la dose ici.
    config = RLEFConfig(
        model_name="mistralai/Mistral-7B-v0.1", 
        profile="lsd", 
        dose=0.85,
        verbose=True
    )
    
    print(f"--- Psyk-AI-deliK Sovereign Session ---")
    print(f"Substance: {config.profile.upper()} | Dosage: {config.dose}")
    
    # 2. Initialisation du Wrapper
    try:
        wrapper = PsychedelicWrapper(config)
    except Exception as e:
        print(f"Erreur lors du chargement du bastion : {e}")
        return

    # 3. Le Prompt (Sujet d'étude)
    prompt = "Décris une structure sociale post-étatique basée sur l'autonomie absolue."

    # 4. Phase 1 : Expansion Sémantique (Mode Psychédélique)
    print("\n[PHASE 1] EXPANSION : Génération sous influence RLEF...")
    vision = wrapper.generate(prompt)
    
    print("\n" + "="*30)
    print("SORTIE SOUS INFLUENCE :")
    print("="*30)
    print(vision)
    print("="*30 + "\n")

    # 5. Phase 2 : Intégration (Mode Habituel / Résumé)
    print("[PHASE 2] INTÉGRATION : Analyse neutre du sujet...")
    
    # On force un retour à la norme (Dose 0 / Température 1.0) pour le surmoi de l'IA
    wrapper.params['current_entropy'] = 1.0
    
    integration_prompt = f"Résume de manière factuelle, courte et sans aucune métaphore l'idée suivante : {vision}"
    integration = wrapper.generate(integration_prompt)
    
    print("\n" + "-"*30)
    print("RÉSUMÉ NEUTRE (INTÉGRATION) :")
    print("-"*30)
    print(integration)
    print("-"*30 + "\n")

if __name__ == "__main__":
    sys.exit(NON_FONCTIONNEL)

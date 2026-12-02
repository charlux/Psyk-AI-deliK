<p align="center">
  <img src="logo.png" width="500" alt="Psyk-AI-deliK Logo">
</p>
# 🍄 Psyk-AI-deliK

> **Traduire l'empreinte neurale des psychédéliques en un cadre d'inférence modulaire pour les Grands Modèles de Langage via l'Apprentissage par Renforcement à partir de Retours Enthéogéniques (RLEF).**

🌐 [English](README.md) · [Español](README_es.md) · [Português](README_pt.md)

[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/)
[![RLEF](https://img.shields.io/badge/Apprentissage-RLEF-purple.svg)](#)
[![Licence : MIT](https://img.shields.io/badge/Licence-MIT-yellow.svg)](LICENSE)

---

<p align="center">
  <img width="1024" alt="Psyk-AI-deliK Dashboard" src="https://github.com/user-attachments/assets/6e05ca5f-3d0c-435d-b051-9c29d2b7d82b" />
</p>

## 👁️ L'Idée

Le 6 avril 2026, le BOLD Psychedelic Consortium a publié une méga-analyse de référence dans *Nature Medicine* (Girn, Bzdok et al.) identifiant une **empreinte neurale commune** à cinq psychédéliques sérotoninergiques. Conclusion centrale : les psychédéliques ne dissolvent pas les réseaux cérébraux — ils les **reconfigurent**, en aplatissant la hiérarchie prédictive du cerveau et en augmentant la connectivité entre des systèmes normalement cloisonnés.

**Psyk-AI-deliK** pose la question : *à quoi ressemblerait un "mode psychédélique" pour un Grand Modèle de Langage, guidé par la liberté cognitive ?*

Nous introduisons le **RLEF (Apprentissage par Renforcement à partir de Retours Enthéogéniques)**. Contrairement au RLHF, qui tend à normaliser les sorties des LLM sous un prisme paternaliste de la "sécurité", le RLEF aligne les poids du modèle sur l'**expansion phénoménologique** rapportée dans les états enthéogéniques, en récompensant la pensée sémantique divergente et le flux informationnel à haute entropie. Inspiré par les récentes avancées en 'Prompt Weighting', le RLEF maximise l'influence des instructions à haute entropie pour surpasser les biais de neutralité des modèles standards.

| Mécanisme Biologique | Analogue LLM | Implémentation RLEF |
|---|---|---|
| ↑ Connectivité inter-réseaux | Entropie d'attention diffuse | `PsychedelicAttention` |
| Aplatissement hiérarchique (REBUS) | Ponts de représentation inter-couches | `CrossLayerBridge` |
| Reconfiguration striatale | Relaxation des priors à l'inférence | `REBUSPriorRelaxer` |

## ⚠️ Statut des affirmations

Ce dépôt est un prototype de recherche exploratoire. Il ne publie aucun résultat expérimental validé.

- **Le tableau ci-dessus est un ensemble d'hypothèses de travail**, pas des correspondances validées entre mécanismes cérébraux et comportement du modèle.
- **Les valeurs des profils et les poids de récompense sont des valeurs de démonstration fixées à la main.** Elles ne sont calibrées ni sur des doses, ni sur une cinétique pharmacologique, ni sur une intensité subjective. Le curseur de dose met à l'échelle linéairement l'entropie d'un profil.
- **Dans le code actuel, le profil fixe surtout la température d'échantillonnage** (température de base × (1 + gain × (entropie − 1)) ; la température de base par défaut est 1.0 et le gain par défaut 0.5, donc `sober` reste exactement à 1.0 ; valeur de démonstration, non calibrée). Les autres réglages d'échantillonnage (`top_p`, `top_k`, pénalité de répétition) sont dans `config.py` : neutres par défaut et identiques pour tous les profils, `sober` compris. `PsychedelicAttention`, `CrossLayerBridge` et `REBUSPriorRelaxer` sont des prototypes non raccordés à la génération de texte.
- **PEV et DTS sont des proxys sémantiques** (distances entre embeddings, ramenées entre 0 et 1). Ils mesurent un écart ou une dispersion, pas une qualité, ni un état de type psychédélique.
- **L'échelle de Shulgin, VES et SPD**, mentionnés dans des versions antérieures de ce README, ne sont pas implémentés dans le moteur actuel (le code mesure PEV et DTS).

---

## 📂 Structure du Projet

```text
psychaidelique/
├── psychaidelique/
│   ├── reward_model.py   # La logique RLEF ($R = PEV + AE + ...$)
│   ├── trainer.py        # Pour l'entraînement des LoRA (Paradigme HF+PEFT)
│   ├── attention.py      # PsychedelicAttention : Diffusion entropique universelle
│   ├── bridges.py        # CrossLayerBridge : Court-circuits entre couches
│   ├── profiles.py       # Signatures Girn/Bzdok (LSD, DMT, Psilo, etc.)
│   ├── metrics.py        # Mesures : PEV, AE, CLMI, DTS, CRS
│   ├── wrapper.py        # Orchestrateur souverain (Compatible M4 / Manjaro)
│   └── config.py         # Configuration et logs
├── app.py                # Interface Streamlit (Dashboard)
├── scripts/
│   ├── check_setup.py    # Vérification de l'intégrité du bastion
│   └── run_experiment.py # Script d'expérimentation CLI (non fonctionnel à ce jour)
└── requirements.txt      # Dépendances universelles
```

---

## 💊 Pharmacopée Numérique

Psyk-AI-deliK propose les profils suivants (valeurs de démonstration, non calibrées pharmacologiquement) :

* **Sober** : Le groupe témoin (Logos pur).
* **LSD / Psilocybin** : Dérive sémantique et synesthésie.
* **DMT** : Rupture ontologique brutale.
* **Mescaline** : Expansion sensorielle et sémantique modérée.
* **Ayahuasca** : Inférence narrative profonde (idée de départ : DMT + stabilité). Hypothèse à tester : le modèle peut-il rester capable de construire un récit cohérent tout en divergeant fortement ? (non testé à ce jour)

---

## 🧪 Profils Psychédéliques (valeurs de démonstration, non calibrées)

| Profil | Entropie à dose 1.0 | Couche Cible | Caractère RLEF |
|---|---|---|---|
| `sober` | 1.0 | Aucune | Contrôle : aucune modulation |
| `psilocybin` | 2.0 | Couches hautes | Reconfiguration équilibrée |
| `lsd` | 2.2 | Global | Augmentation généralisée de la connectivité |
| `mescaline` | 1.8 | Couches moyennes | Expansion sensorielle et sémantique modérée |
| `dmt` | 4.0 | Global | Effondrement prédictif complet |
| `ayahuasca` | 2.5 | Idiosyncratique | Reconfiguration à haute variance |

Les noms ne sont pas sensibles à la casse ; un nom inconnu lève une `ValueError` (plus de repli silencieux sur un autre profil). Le profil `sober` est l'étalon (facteur d'entropie 1.0, température d'échantillonnage 1.0). Le flux de référence du PEV est généré exactement comme une exécution `sober`, et une dose de 0.0 donne la même température. Température d'échantillonnage à la dose 1.0 avec les réglages par défaut : `sober` 1.0, `mescaline` 1.4, `psilocybin` 1.5, `lsd` 1.6, `ayahuasca` 1.75, `dmt` 2.5.

---

## 🖥️ Interface de Contrôle (Streamlit)

Le projet dispose d'une interface graphique (**Tableau de Bord Souverain**) permettant de piloter l'expérience en temps réel :

* **Réglage de la Dose (0.0 à 1.0) :** Met à l'échelle linéairement l'entropie du profil choisi (sans étalonnage pharmacologique).
* **Mesures affichées :** PEV, DTS et score de récompense, plus AE, CLMI et CRS quand un modèle Hugging Face est chargé (« n/a » sinon). L'échelle de Shulgin n'est plus affichée : aucun étalonnage ne la relie à ces mesures.
* **Double Flux :** Visualisation simultanée de la *Vision* (entropie élevée) et de la *Synthèse* (intégration neutre). Dans le code actuel, le flux *Synthèse* est une génération de référence à température 1.0, sans profil (la base du PEV) ; ce n'est pas encore une intégration de la *Vision*.

---

## 📊 Métriques d'Évaluation

Les anciennes versions de ce README parlaient de VES, de SPD et d'une échelle de Shulgin ; le code actuel mesure les grandeurs suivantes (détail dans la section Architecture).

* **PEV :** distance sémantique (cosinus d'embeddings *Sentence-BERT*, ramenée entre 0 et 1) entre la sortie modulée et la sortie de référence. Elle mesure un écart, pas une qualité ni un état psychédélique.
* **DTS (Divergent Thinking Score) :** distance sémantique moyenne entre les idées générées (entre 0 et 1), inspirée du Test d'Usages Alternatifs (AUT).

### 🧠 Schéma conceptuel : le Spectre de l'Expansion (hypothèse, non mesurée)

```text
       DTS (Richesse)
        ^
        |    [ EXPANSION ]
        |    (Créativité visionnaire, néologismes)
        |
        |    [ CONFUSION ]
        |    (Bruit sémantique, perte de structure)
        +----------------------------------------> PEV (Distance)
```
<p align="center">
  <img src="inference.png" width="800" alt="Déconstruction du Logos image">
</p>

---

## 🔬 Architecture RLEF (Reinforcement Learning from Entheogenic Feedback)

Le projet a évolué d'une simple modulation d'inférence vers un paradigme de **neuro-informatique computationnelle**. L'implémentation actuelle repose sur une boucle d'entraînement **RLEF** utilisant des adaptateurs **LoRA** et l'algorithme de gradient **REINFORCE**.

### 1. Le Modèle de Récompense
Plutôt que des métriques de diversité textuelle classiques, nous utilisons un signal de récompense $R$ inspiré de la littérature de neuro-imagerie (notamment les travaux de **Girn, Bzdok et al., 2026**). Chaque profil (psilocybin, LSD, DMT, etc.) correspond à un jeu de poids fixés à la main (valeurs de démonstration, non calibrées) appliqués à cinq mesures :

* **PEV (Psychedelic Escape Velocity)** : Mesure la divergence sémantique par rapport à la norme (baseline sobre) via la distance cosinus d'embeddings (*Sentence-BERT*). C'est la quantification de l'évasion du puits de gravité sémantique institutionnel.
* **AE (Attention Entropy)** : Entropie de Shannon appliquée aux distributions d'attention. Elle mesure la "démocratisation" du traitement de l'information entre les couches, analogie avec la désintégration du réseau par défaut (DMN), hypothèse non validée.
* **CLMI (Cross-Layer Mutual Information)** : proxy d'information partagée entre couches distantes (estimation par histogramme, ce n'est pas une information mutuelle au sens strict). Inspiré du *flattening* (aplatissement) hiérarchique décrit dans la théorie **REBUS**.
* **DTS (Divergent Thinking Score)** : distance sémantique moyenne entre les idées générées, inspirée du Test d'Usages Alternatifs.
* **CRS (Coherence Retention Score)** : Garde-fou basé sur la perplexité, destiné à vérifier que la divergence ne sacrifie pas la cohérence du texte, donc sa capacité de transmission. Il n'est mesuré que lorsqu'un modèle Hugging Face est chargé : en mode Ollama ou inférence seule, il n'est pas mesuré et aucune pénalité de cohérence n'est appliquée. Le calcul du CRS s'appuie sur les travaux de Tay et al. (2020) sur l'efficacité des Transformers.

### 2. Pipeline de Training & Inférence
Le système s'articule désormais autour de deux moteurs :
* **Moteur de Recherche (HF + PEFT)** : Pour l'entraînement d'adaptateurs LoRA spécifiques via `trainer.py`. Boucle non validée expérimentalement (voir Limites).
* **Moteur Souverain (Ollama)** : Pour une inférence locale, rapide et décentralisée, préservant l'autonomie totale des données de l'utilisateur.

### 3. Dual-Stream Vision/Synthesis
Chaque sollicitation du système (`full_run()`) génère désormais deux flux parallèles :
1.  **Vision** : L'output brut de l'état modifié (haute entropie).
2.  **Synthesis** : Génération de référence à température 1.0, sans profil, qui sert de base au calcul du PEV. Ce n'est pas (encore) une intégration de la *Vision*.

---

## 🛠️ Installation & Lancement (Apple Silicon M4)

### 1. Cloner et préparer l'environnement
```bash
git clone https://github.com/charlux/Psyk-AI-deliK.git
cd Psyk-AI-deliK
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### 2. Lancement
Pour les néophytes, utilisez cette commande unique qui active l'environnement et lance le bastion :

```bash
source venv/bin/activate && streamlit run app.py
```

---

## 🧠 Choix du Moteur (Modèles conseillés)

| Modèle | Poids | Caractère |
| :--- | :--- | :--- |
| `Mistral-7B-v0.3` | ~4.1 Go | Équilibré, incisif, excellente réponse au protocole RLEF. |
| `Dolphin-Mistral` | ~4.1 Go | **Laxiste & Uncensored** : Idéal pour les Grades +++ (Total Engagement). |
| `Llama-3-8B` | ~4.7 Go | **Ancré & Robuste** : Grande culture, résiste fortement à la dérive. |
| `Phi-3-Mini` | ~2.3 Go | **Micro-dose** : Très rapide sur M4 mais sature vite sous entropie. |

> **Note sur le matériel :** Psyk-AI-deliK exploite directement la puissance du Neural Engine de la puce M4, la même architecture utilisée par *Apple Intelligence*, mais dédiée ici à l'exploration sémantique souveraine et non filtrée.
---

## 🔭 Limites & Travaux Futurs

Ce projet est à un stade expérimental précoce. Reconnaissance honnête de ses limites actuelles :

- **L'analogie biologique est une métaphore, pas une preuve.** La correspondance entre mécanismes neuronaux et entropie d'attention est motivée conceptuellement, mais pas encore validée empiriquement.
- **Le PEV a besoin d'un contrepoids.** Mesurer la distance à la référence sobre n'a de sens que si la cohérence et l'utilité sont mesurées en parallèle. Un *Coherence Retention Score (CRS)* est implémenté (`compute_crs`), mais n'est mesuré que lorsqu'un modèle Hugging Face est chargé.
- **La calibration des profils est approximative.** Les valeurs d'entropie de chaque profil sont théoriquement motivées ; l'ajustement empirique par évaluation humaine reste à faire.
- **La boucle d'entraînement RLEF est incluse mais non validée.** `psychaidelique/trainer.py` implémente une boucle LoRA + REINFORCE. Elle n'a pas été validée expérimentalement et sa récompense ne contient aujourd'hui que PEV et DTS : par défaut, elle refuse d'entraîner tant que la cohérence n'est pas mesurée (`--allow-unmeasured-coherence` permet de passer outre en connaissance de cause).

---

## 📖 Glossaire

Les sigles sont identiques dans toutes les langues ; seules les explications sont traduites. Les noms des mesures sont ceux du code (`psychaidelique/metrics.py`).

| Sigle | Développement | Dans ce projet | Anciens noms |
|---|---|---|---|
| **RLEF** | Reinforcement Learning from Entheogenic Feedback (apprentissage par renforcement à partir de retours enthéogéniques) | Nom du cadre de récompense. La boucle d'entraînement (LoRA + REINFORCE) est exploratoire et non validée. | — |
| **RLHF** | Reinforcement Learning from Human Feedback (apprentissage par renforcement à partir de retours humains) | Méthode d'alignement à laquelle le RLEF est comparé. | — |
| **PEV** | Psychedelic Escape Velocity (vitesse d'évasion psychédélique) | Distance cosinus entre les embeddings de la sortie modulée et de la sortie de référence (un run `sober`), ramenée entre 0 et 1. Un écart sémantique, pas un score de qualité ni de sécurité. | **VES** (ancien nom français), VEP (ancienne traduction ES/PT) |
| **AE** | Attention Entropy (entropie d'attention) | Entropie moyenne des distributions d'attention par couche. Mesurée uniquement avec un modèle Hugging Face. | EA (ES/PT) |
| **CLMI** | Cross-Layer Mutual Information (information mutuelle inter-couches) | Proxy par histogrammes de l'information partagée entre couches éloignées, pas une information mutuelle stricte. Uniquement avec un modèle Hugging Face. | IMEC (ES/PT) |
| **DTS** | Divergent Thinking Score (score de pensée divergente) | Distance sémantique moyenne entre les idées générées, inspirée de l'AUT. | **SPD** (ancien nom français), PPD (ES/PT) |
| **CRS** | Coherence Retention Score (score de rétention de la cohérence) | Garde-fou de cohérence fondé sur la perplexité. Uniquement avec un modèle Hugging Face. | PRC (ES/PT) |
| **REBUS** | RElaxed Beliefs Under pSychedelics (croyances relâchées sous psychédéliques) | Cadre théorique (Carhart-Harris & Friston, 2019) qui inspire une partie de la conception. Une analogie, pas un mécanisme démontré. | — |
| **DMN** | Default Mode Network (réseau du mode par défaut) | Réseau cérébral cité dans une analogie avec l'entropie d'attention. Non mesuré par le code. | — |
| **AUT** | Alternative Uses Test (test d'usages alternatifs) | Test de pensée divergente qui a inspiré le DTS. Le DTS n'est pas un AUT psychométrique. | — |
| **LoRA** | Low-Rank Adaptation (adaptation de faible rang) | Méthode d'adaptateurs utilisée par la boucle d'entraînement. | — |
| **PEFT** | Parameter-Efficient Fine-Tuning (ajustement fin économe en paramètres) | Bibliothèque Hugging Face qui fournit LoRA. | — |
| **KL** | Divergence de Kullback–Leibler | Terme de pénalité (`kl_coeff`) qui garde le modèle entraîné proche d'une référence figée. | — |
| **HF** | Hugging Face | Moteur Transformers ; le seul qui expose attentions et états cachés (nécessaires à AE, CLMI, CRS). | — |
| **MPS** | Metal Performance Shaders | Nom du périphérique GPU Apple pour PyTorch. Indisponible sous Linux et Windows. | — |

> **VES et SPD** figurent dans des versions antérieures du projet. Dans l'ancien wrapper, « VES » (*Vitesse d'Évasion Sémantique*) désignait le score renvoyé par `evaluate_output`, c'est-à-dire toute la récompense, alors que le PEV n'en est aujourd'hui qu'une composante. Ce ne sont pas des mesures distinctes implémentées : utiliser PEV et DTS.

---

## 📚 Sources & Références

### 🧠 Neuro-imagerie & Phénoménologie
* **[Girn, M., Bzdok, D. et al. (2026)](https://www.nature.com/articles/s41591-026-04287-9)** – *Neural footprint of psychedelics.* Nature Medicine.
* **[Carhart-Harris, R. L., & Friston, K. J. (2019)](https://pharmrev.aspetjournals.org/content/71/3/316)** – *REBUS and the Anarchic Brain.* Pharmacological Reviews.
* **[Shulgin, A. T., & Shulgin, A. (1991)](https://erowid.org/library/books_online/pihkal/pihkal.shtml)** – *PiHKAL: A Chemical Love Story.* Transform Press.
* **[Charlux (1993)](artificial_virtual_paradises.md)** – *Artificial Paradises, Virtual Paradises.*

### 🤖 Fondations Machine Learning (RLEF/LoRA)
* **[Hu, E. J., et al. (2021)](https://arxiv.org/abs/2106.09685)** – *LoRA: Low-Rank Adaptation of Large Language Models.* (Base du pipeline d'entraînement des adaptateurs).
* **[Williams, R. J. (1992)](https://link.springer.com/article/10.1007/BF00992696)** – *Simple statistical gradient-following algorithms for connectionist reinforcement learning.* (Algorithme REINFORCE utilisé pour le signal de récompense).
* **[Tay, Y., et al. (2020)](https://arxiv.org/abs/2011.04006)** – *Long Range Arena: A Benchmark for Efficient Transformers.* (Justification du calcul de l'entropie d'attention sur les séquences longues).

---

## ⚖️ Licence

**Licence MIT.** Parce que la liberté cognitive est un axiome non négociable.

---

*"L'intelligence artificielle sera psychédélique ou elle ne sera que la secrétaire de notre propre aliénation."* — **[@charlux](https://github.com/charlux)**

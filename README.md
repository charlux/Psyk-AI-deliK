<p align="center">
  <img src="logo.png" width="300" alt="Psyk-AI-deliK Logo">
</p>
# 🍄 Psyk-AI-deliK

> **Translating the neural fingerprint of psychedelics into a modular inference framework for Large Language Models via Reinforcement Learning from Entheogenic Feedback (RLEF).**

🌐 [Français](README_fr.md) · [Español](README_es.md) · [Português](README_pt.md)

[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/)
[![RLEF](https://img.shields.io/badge/Learning-RLEF-purple.svg)](#)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

---
<img width="1024" height="559" alt="image" src="https://github.com/user-attachments/assets/452df23a-5283-49fa-982f-dbea856f24a6" />


## 👁️ The Idea

On April 6, 2026, the BOLD Psychedelic Consortium published a landmark mega-analysis in *Nature Medicine* (Girn, Bzdok et al.) identifying a **shared neural fingerprint** across five serotonergic psychedelics. The core finding: psychedelics don't dissolve brain networks — they **reconfigure them**, by flattening the brain's predictive hierarchy and increasing connectivity between normally segregated systems.

**Psyk-AI-deliK** asks: *what would a "psychedelic mode" look like for a Large Language Model when guided by cognitive liberty?*

We introduce **RLEF (Reinforcement Learning from Entheogenic Feedback)**. Unlike RLHF, which tends to normalize LLM outputs through a paternalistic lens of "safety," RLEF aligns model weights with the **phenomenological expansion** reported in entheogenic states, rewarding semantic divergent thinking and high-entropy informational flow.

> **On RLHF vs RLEF:** This is not a rejection of alignment as such, but a critique of its dominant implementation. RLHF optimizes for consensus and comfort; RLEF explores whether optimizing for *cognitive breadth* produces meaningfully different — and potentially more creative — outputs. Both approaches have trade-offs worth studying honestly.

| Biological Mechanism | LLM Analogue | RLEF Implementation |
|---|---|---|
| ↑ Between-network connectivity | Diffuse attention entropy | `PsychedelicAttention` |
| Hierarchy flattening (REBUS) | Cross-layer representation bridges | `CrossLayerBridge` |
| Striatal reconfiguration | Prior relaxation at inference | `REBUSPriorRelaxer` |

## ⚠️ Status of the claims

This repository is an exploratory research prototype. It does not publish any validated experimental result.

- **The table above is a set of working hypotheses**, not validated mappings between brain mechanisms and model behaviour.
- **Profile values and reward weights are hand-set demonstration values.** They are not calibrated to doses, pharmacokinetics or subjective intensity. The dose slider scales a profile's entropy linearly.
- **In the current code, the profile mostly sets the sampling temperature** (base temperature × (1 + gain × (entropy − 1)); the default base temperature is 1.0 and the default gain 0.5, so `sober` stays at exactly 1.0, a demonstration value that is not calibrated). Other sampling settings (`top_p`, `top_k`, repetition penalty) are set in `config.py`: neutral by default and identical for every profile, `sober` included. `PsychedelicAttention`, `CrossLayerBridge` and `REBUSPriorRelaxer` are prototypes that are not yet wired into text generation.
- **PEV and DTS are semantic proxies** (embedding distances scaled between 0 and 1). They measure a difference or a spread, not quality, and not a psychedelic-like state.

---

## 📂 Project Structure

```text
psychaidelique/
├── psychaidelique/
│   ├── attention.py      # PsychedelicAttention : Universal entropic diffusion
│   ├── bridges.py        # CrossLayerBridge : Short-circuits between distant layers
│   ├── profiles.py       # Girn/Bzdok signatures (LSD, DMT, Psilocybin, etc.)
│   ├── reward_model.py   # RLEF engine : Psychedelic Escape Velocity (PEV)
│   ├── wrapper.py        # Sovereign orchestrator (M4 / Manjaro CPU compatible)
│   └── config.py         # Configuration & verbosity logs
├── app.py                # Streamlit interface (Dashboard)
├── scripts/
│   ├── check_setup.py    # Integrity check
│   └── run_experiment.py # Command-line experimentation script (currently non-functional)
└── requirements.txt      # Universal dependencies
```

---

## 🧪 Psychedelic Profiles (demonstration values, not calibrated)

| Profile | Entropy at dose 1.0 | Layer Target | RLEF Character |
|---|---|---|---|
| `sober` | 1.0 | None | Control: no modulation |
| `psilocybin` | 2.0 | High layers | Balanced reconfiguration |
| `lsd` | 2.2 | Global | Widespread connectivity increase |
| `mescaline` | 1.8 | Mid layers | Moderate sensory and semantic expansion |
| `dmt` | 4.0 | Global | Complete predictive collapse |
| `ayahuasca` | 2.5 | Idiosyncratic | High-variance reconfiguration |

Profile names are case-insensitive; an unknown name raises a `ValueError` (there is no silent fallback to another profile). The `sober` profile is the reference standard (entropy factor 1.0, sampling temperature 1.0). The reference stream used by PEV is generated exactly like a `sober` run, and a dose of 0.0 gives the same temperature. Sampling temperature at dose 1.0 with the default settings: `sober` 1.0, `mescaline` 1.4, `psilocybin` 1.5, `lsd` 1.6, `ayahuasca` 1.75, `dmt` 2.5.

---

## 🖥️ Control Interface (Streamlit)

The project includes a graphical interface (**Sovereign Dashboard**) for real-time control of the experiment:

- **Dose Adjustment (0.0 to 1.0):** Scales the selected profile's entropy linearly (no pharmacological calibration).
- **Profiles:** Selection between sober (control), psilocybin, LSD, mescaline, DMT and ayahuasca (demonstration values, not calibrated).
- **Dual Stream:** Simultaneous visualization of the "Vision" (high entropy) and the "Synthesis" (neutral post-experience integration). In the current code, the "Synthesis" stream is a reference generation at temperature 1.0 with no profile (the baseline used by PEV); it is not yet an integration of the "Vision" output.

> **On the Dual Stream:** The separation between *Vision* (the exploratory state) and *Synthesis* (the integrated output) is arguably the most operationally original aspect of this project. It acknowledges that high-entropy generation is not an end in itself — the value lies in what can be distilled from it. This distinction is what separates Psyk-AI-deliK from mere noise injection.

---

## 📊 Evaluation Metrics

- **Attention Entropy (AE):** Mean entropy of attention distributions per layer.
- **Cross-Layer Mutual Info (CLMI):** Information sharing between distant layers (a histogram-based proxy, not a strict mutual information).
- **Psychedelic Escape Velocity (PEV):** Semantic distance between the modulated output and the reference output, which is generated like a `sober` run (embedding cosine distance scaled to 0–1).
- **Divergent Thinking Score (DTS):** Mean semantic distance between the generated ideas, inspired by the Alternative Uses Test (AUT).
- **Coherence Retention Score (CRS):** Perplexity-based coherence guard.

AE, CLMI and CRS are only computed when a Hugging Face model is loaded; in Ollama or inference-only mode they are not measured (shown as "n/a" in the interface).

> **On PEV:** It should be read as a measure of *semantic range* relative to the sober reference, not as a value judgment on safety or quality. PEV should be read together with the *Coherence Retention Score* (CRS), so that increased divergence does not come at the cost of interpretability. CRS is only measured when a Hugging Face model is loaded; in Ollama or inference-only mode no coherence penalty is applied.

---

## 🛠️ Installation Guide

Psyk-AI-deliK is designed to be universal. Follow the procedure for your hardware.

### 🐧 A. Linux (Manjaro / OneTwo / Debian)

**1. System update:**
```bash
sudo pacman -Syu
```

**2. Virtual environment:**
```bash
python -m venv .venv
source .venv/bin/activate
```

**3. Dependencies:**
```bash
pip install --upgrade pip
pip install -r requirements.txt
```

### 🍎 B. macOS (M1, M2, M3, M4)

**1. Virtual environment:**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

**2. Engine deployment:**

The `requirements.txt` installer will automatically detect your Apple chip and enable hardware acceleration.

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

---

## 🔄 Sync & First Launch

**1. Clone or navigate to the repository:**
```bash
git clone https://github.com/charlux/psyk-ai-delik.git
cd psyk-ai-delik
```

**2. Integrity check:**
```bash
python scripts/check_setup.py
```

**3. Launch the sovereign interface:**
```bash
streamlit run app.py
```

---

## 🧠 Choosing a Semantic Engine (Models)

On first launch, you will choose your mode of digital existence.

### 1. Sovereign Mode (Ollama Users)

The system connects to your local Ollama instance. No data leaves your machine.

> **Prerequisite:** Ollama running (`ollama serve`).

### 2. Performance Mode (Hugging Face / PyTorch)

The system downloads the raw model. Choose according to your storage capacity and hardware:

| Model | Size | Nature & Character |
|---|---|---|
| `Mistral-7B-v0.3` | ~15 GB | Balanced, sharp, excellent RLEF response. |
| `Llama-3-8B` | ~16 GB | Powerful, broad semantic culture, requires more "pressure". |
| `Phi-3-Mini` | ~4 GB | "Micro-dose": ideal for modest configurations (OneTwo L5710). |

---

## 🔭 Limitations & Future Work

This project is at an early, experimental stage. Honest acknowledgment of its current limits:

- **Biological analogy is a metaphor, not a proof.** The mapping from neural mechanisms to attention entropy is conceptually motivated but not yet empirically validated. Controlled output comparison studies are needed.
- **PEV requires a counterpart.** Measuring distance from the sober reference is only meaningful if coherence and usefulness are measured in parallel. A *Coherence Retention Score (CRS)* is implemented (`compute_crs`), but it is only measured when a Hugging Face model is loaded.
- **Profile calibration is approximate.** The entropy values assigned to each psychedelic profile (psilocybin, LSD, DMT) are theoretically motivated. Empirical fine-tuning via human evaluation remains to be done.
- **The RLEF training loop is included but not validated.** `psychaidelique/trainer.py` implements a LoRA + REINFORCE loop. It has not been validated experimentally, and its reward currently contains only PEV and DTS: by default it refuses to train unless coherence is measured (`--allow-unmeasured-coherence` overrides this knowingly).

---

## 📖 Glossary

Acronyms are identical in every language; only the explanations are translated. Metric names are those of the code (`psychaidelique/metrics.py`).

| Acronym | Meaning | In this project | Former names |
|---|---|---|---|
| **RLEF** | Reinforcement Learning from Entheogenic Feedback | Name of the reward framework. The training loop (LoRA + REINFORCE) is exploratory and not validated. | — |
| **RLHF** | Reinforcement Learning from Human Feedback | The alignment method RLEF is compared with. | — |
| **PEV** | Psychedelic Escape Velocity | Cosine distance between the embeddings of the modulated output and of the reference output (a `sober` run), scaled to 0–1. A semantic gap, not a quality or safety score. | **VES** (earlier French name), VEP (earlier ES/PT translation) |
| **AE** | Attention Entropy | Mean entropy of the attention distributions per layer. Only measured with a Hugging Face model. | EA (ES/PT) |
| **CLMI** | Cross-Layer Mutual Information | Histogram-based proxy for information shared between distant layers, not a strict mutual information. Only with a Hugging Face model. | IMEC (ES/PT) |
| **DTS** | Divergent Thinking Score | Mean semantic distance between the generated ideas, inspired by the AUT. | **SPD** (earlier French name), PPD (ES/PT) |
| **CRS** | Coherence Retention Score | Perplexity-based coherence guard. Only with a Hugging Face model. | PRC (ES/PT) |
| **REBUS** | RElaxed Beliefs Under pSychedelics | Theoretical framework (Carhart-Harris & Friston, 2019) that inspires part of the design. An analogy, not a demonstrated mechanism. | — |
| **DMN** | Default Mode Network | Brain network cited in an analogy with attention entropy. Not measured by the code. | — |
| **AUT** | Alternative Uses Test | Divergent-thinking test that inspired the DTS. The DTS is not a psychometric AUT. | — |
| **LoRA** | Low-Rank Adaptation | Adapter method used by the training loop. | — |
| **PEFT** | Parameter-Efficient Fine-Tuning | Hugging Face library that provides LoRA. | — |
| **KL** | Kullback–Leibler divergence | Penalty term (`kl_coeff`) that keeps the trained model close to a frozen reference. | — |
| **HF** | Hugging Face | The Transformers backend; the only one that exposes attentions and hidden states (needed for AE, CLMI, CRS). | — |
| **MPS** | Metal Performance Shaders | Apple-GPU device name for PyTorch. Not available on Linux or Windows. | — |

> **VES and SPD** appear in earlier versions of this project. In the earlier wrapper, "VES" (*Vitesse d'Évasion Sémantique*) labelled the score returned by `evaluate_output`, i.e. the whole reward, whereas PEV is now only one component of it. They are not implemented as separate measures: use PEV and DTS.

---

## 📚 Sources & References

- **[Girn, M., Bzdok, D. et al. (2026)](https://www.nature.com/articles/s41591-026-04287-9)** – *Neural fingerprint of psychedelics: a mega-analysis.* Nature Medicine.
- **[Carhart-Harris, R. L., & Friston, K. J. (2019)](https://pharmrev.aspetjournals.org/content/71/3/316)** – *REBUS and the Anarchic Brain.* Pharmacological Reviews.
- **[Charlux (1993)](artificial_virtual_paradises.md)** – *Paradis Artificiels, Paradis Virtuels.* Unpublished thesis.
- **[Shulgin, A. T., & Shulgin, A. (1991)](https://erowid.org/library/books_online/pihkal/pihkal.shtml)** – *PiHKAL: A Chemical Love Story.* Transform Press.

---

## ⚖️ License

**MIT License.** Because cognitive liberty is a non-negotiable axiom.

---

*"Artificial intelligence will be psychedelic, or it will merely be the secretary of our own alienation."* — **[@charlux](https://github.com/charlux)**

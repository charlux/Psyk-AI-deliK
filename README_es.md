<p align="center">
  <img src="logo.png" width="300" alt="Psyk-AI-deliK Logo">
</p>
# 🍄 Psyk-AI-deliK

> **Traducir la huella neural de los psicodélicos en un marco de inferencia modular para Grandes Modelos de Lenguaje mediante Aprendizaje por Refuerzo a partir de Retroalimentación Entéogena (RLEF).**

🌐 [English](README.md) · [Français](README_fr.md) · [Português](README_pt.md)

[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/)
[![RLEF](https://img.shields.io/badge/Aprendizaje-RLEF-purple.svg)](#)
[![Licencia: MIT](https://img.shields.io/badge/Licencia-MIT-yellow.svg)](LICENSE)

---

<img width="1024" height="559" alt="image" src="https://github.com/user-attachments/assets/a275fa7c-a1e1-48ca-a390-535069fa57b7" />


## 👁️ La Idea

El 6 de abril de 2026, el BOLD Psychedelic Consortium publicó un mega-análisis de referencia en *Nature Medicine* (Girn, Bzdok et al.) identificando una **huella neural común** en cinco psicodélicos serotoninérgicos. Conclusión central: los psicodélicos no disuelven las redes cerebrales — las **reconfiguran**, aplanando la jerarquía predictiva del cerebro y aumentando la conectividad entre sistemas normalmente segregados.

**Psyk-AI-deliK** plantea la pregunta: *¿cómo sería un "modo psicodélico" para un Gran Modelo de Lenguaje, guiado por la libertad cognitiva?*

Presentamos el **RLEF (Aprendizaje por Refuerzo a partir de Retroalimentación Entéogena)**. A diferencia del RLHF, que tiende a normalizar los outputs de los LLM bajo una lente paternalista de "seguridad", el RLEF alinea los pesos del modelo con la **expansión fenomenológica** reportada en estados enteogénicos, recompensando el pensamiento semántico divergente y el flujo informacional de alta entropía.

> **Sobre RLHF vs RLEF:** No se trata de un rechazo del alineamiento como tal, sino de una crítica a su implementación dominante. El RLHF optimiza para el consenso y la comodidad; el RLEF explora si optimizar para la *amplitud cognitiva* produce outputs significativamente diferentes — y potencialmente más creativos. Ambos enfoques tienen compromisos que vale la pena estudiar con honestidad.

| Mecanismo Biológico | Análogo LLM | Implementación RLEF |
|---|---|---|
| ↑ Conectividad entre redes | Entropía de atención difusa | `PsychedelicAttention` |
| Aplanamiento jerárquico (REBUS) | Puentes de representación entre capas | `CrossLayerBridge` |
| Reconfiguración estriatal | Relajación de priors en la inferencia | `REBUSPriorRelaxer` |

## ⚠️ Estado de las afirmaciones

Este repositorio es un prototipo de investigación exploratorio. No publica ningún resultado experimental validado.

- **La tabla anterior es un conjunto de hipótesis de trabajo**, no correspondencias validadas entre mecanismos cerebrales y comportamiento del modelo.
- **Los valores de los perfiles y los pesos de la recompensa son valores de demostración fijados a mano.** No están calibrados con dosis, farmacocinética ni intensidad subjetiva. El control de dosis escala linealmente la entropía de un perfil.
- **En el código actual, el perfil fija sobre todo la temperatura de muestreo** (temperatura base × (1 + ganancia × (entropía − 1)); la temperatura base por defecto es 1.0 y la ganancia por defecto 0.5, así que `sober` se queda exactamente en 1.0; valor de demostración, no calibrado). Los demás ajustes de muestreo (`top_p`, `top_k`, penalización de repetición) están en `config.py`: neutros por defecto e idénticos para todos los perfiles, `sober` incluido. `PsychedelicAttention`, `CrossLayerBridge` y `REBUSPriorRelaxer` son prototipos que todavía no están conectados a la generación de texto.
- **La VEP y la PPD son proxies semánticos** (distancias entre embeddings, escaladas entre 0 y 1). Miden una diferencia o una dispersión, no la calidad ni un estado de tipo psicodélico.

---

## 📂 Estructura del Proyecto

```text
psychaidelique/
├── psychaidelique/
│   ├── attention.py      # PsychedelicAttention : Difusión entrópica universal
│   ├── bridges.py        # CrossLayerBridge : Cortocircuitos entre capas distantes
│   ├── profiles.py       # Firmas Girn/Bzdok (LSD, DMT, Psilocibina, etc.)
│   ├── reward_model.py   # Motor RLEF : Velocidad de Escape Psicodélica (VEP)
│   ├── wrapper.py        # Orquestador soberano (Compatible M4 / Manjaro CPU)
│   └── config.py         # Configuración y logs de verbosidad
├── app.py                # Interfaz Streamlit (Dashboard)
├── scripts/
│   ├── check_setup.py    # Verificación de integridad
│   └── run_experiment.py # Script de experimentación por línea de comandos (actualmente no funcional)
└── requirements.txt      # Dependencias universales
```

---

## 🧪 Perfiles Psicodélicos (valores de demostración, no calibrados)

| Perfil | Entropía a dosis 1.0 | Capa Objetivo | Carácter RLEF |
|---|---|---|---|
| `sober` | 1.0 | Ninguna | Control: sin modulación |
| `psilocybin` | 2.0 | Capas altas | Reconfiguración equilibrada |
| `lsd` | 2.2 | Global | Aumento generalizado de conectividad |
| `mescaline` | 1.8 | Capas medias | Expansión sensorial y semántica moderada |
| `dmt` | 4.0 | Global | Colapso predictivo completo |
| `ayahuasca` | 2.5 | Idiosincrática | Reconfiguración de alta varianza |

Los nombres no distinguen mayúsculas de minúsculas; un nombre desconocido lanza un `ValueError` (ya no hay sustitución silenciosa por otro perfil). El perfil `sober` es el patrón de referencia (factor de entropía 1.0, temperatura de muestreo 1.0). El flujo de referencia de la VEP se genera exactamente como una ejecución `sober`, y una dosis de 0.0 da la misma temperatura. Temperatura de muestreo a dosis 1.0 con los ajustes por defecto: `sober` 1.0, `mescaline` 1.4, `psilocybin` 1.5, `lsd` 1.6, `ayahuasca` 1.75, `dmt` 2.5.

---

## 🖥️ Interfaz de Control (Streamlit)

El proyecto incluye una interfaz gráfica (**Panel Soberano**) para el control en tiempo real del experimento:

- **Ajuste de Dosis (0.0 a 1.0):** Escala linealmente la entropía del perfil seleccionado (sin calibración farmacológica).
- **Perfiles:** Selección entre sober (control), psilocibina, LSD, mescalina, DMT y ayahuasca (valores de demostración, no calibrados).
- **Flujo Dual:** Visualización simultánea de la "Visión" (alta entropía) y la "Síntesis" (integración neutra post-experiencia). En el código actual, el flujo «Síntesis» es una generación de referencia a temperatura 1.0, sin perfil (la base de la VEP); todavía no es una integración de la «Visión».

> **Sobre el Flujo Dual:** La separación entre la *Visión* (el estado exploratorio) y la *Síntesis* (el output integrado) es probablemente el aspecto más original y operativo del proyecto. Reconoce que la generación de alta entropía no es un fin en sí misma — el valor reside en lo que puede destilarse de ella.

---

## 📊 Métricas de Evaluación

- **Entropía de Atención (EA):** Entropía media de las distribuciones de atención por capa.
- **Información Mutua Entre Capas (IMEC):** Compartición de información entre capas distantes (proxy basado en histogramas, no una información mutua estricta).
- **Velocidad de Escape Psicodélica (VEP):** Distancia semántica entre la salida modulada y la salida de referencia, generada como una ejecución `sober` (distancia coseno entre embeddings, escalada de 0 a 1).
- **Puntuación de Pensamiento Divergente (PPD):** Distancia semántica media entre las ideas generadas, inspirada en el Test de Usos Alternativos (AUT).
- **Puntuación de Retención de Coherencia (PRC):** Salvaguarda de coherencia basada en la perplejidad.

La EA, la IMEC y la PRC solo se calculan cuando hay un modelo de Hugging Face cargado; en modo Ollama o solo inferencia no se miden (se muestran como «n/a» en la interfaz).

> **Sobre la VEP:** Debe leerse como una medida de la *amplitud semántica* respecto a la referencia sober, no como un juicio de valor sobre la seguridad ni la calidad. La VEP debe leerse junto con la *Puntuación de Retención de Coherencia* (PRC), para que la mayor divergencia no comprometa la inteligibilidad. La PRC solo se mide cuando hay un modelo de Hugging Face cargado; en modo Ollama o solo inferencia no se aplica ninguna penalización de coherencia.

---

## 🛠️ Guía de Instalación

Psyk-AI-deliK está diseñado para ser universal. Sigue el procedimiento correspondiente a tu hardware.

### 🐧 A. Linux (Manjaro / OneTwo / Debian)

**1. Actualización del sistema:**
```bash
sudo pacman -Syu
```

**2. Entorno virtual:**
```bash
python -m venv .venv
source .venv/bin/activate
```

**3. Dependencias:**
```bash
pip install --upgrade pip
pip install -r requirements.txt
```

### 🍎 B. macOS (M1, M2, M3, M4)

**1. Entorno virtual:**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

**2. Despliegue del motor:**

El instalador `requirements.txt` detectará automáticamente tu chip Apple y activará la aceleración por hardware.

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

---

## 🔄 Sincronización & Primer Lanzamiento

**1. Clonar o acceder al repositorio:**
```bash
git clone https://github.com/charlux/psyk-ai-delik.git
cd psyk-ai-delik
```

**2. Verificación de integridad:**
```bash
python scripts/check_setup.py
```

**3. Lanzar la interfaz soberana:**
```bash
streamlit run app.py
```

---

## 🧠 Elección del Motor Semántico (Modelos)

En el primer lanzamiento, deberás elegir tu modo de existencia digital.

### 1. Modo Soberano (Usuarios de Ollama)

El sistema se conecta a tu instancia local de Ollama. Ningún dato sale de tu máquina.

> **Requisito previo:** Ollama en ejecución (`ollama serve`).

### 2. Modo Rendimiento (Hugging Face / PyTorch)

El sistema descarga el modelo en bruto. Elige según tu capacidad de almacenamiento y hardware:

| Modelo | Tamaño | Naturaleza & Carácter |
|---|---|---|
| `Mistral-7B-v0.3` | ~15 GB | Equilibrado, incisivo, excelente respuesta al protocolo RLEF. |
| `Llama-3-8B` | ~16 GB | Potente, amplia cultura semántica, requiere más "presión". |
| `Phi-3-Mini` | ~4 GB | "Micro-dosis": ideal para configuraciones modestas (OneTwo L5710). |

---

## 🔭 Limitaciones & Trabajo Futuro

Este proyecto se encuentra en una etapa experimental temprana. Reconocimiento honesto de sus límites actuales:

- **La analogía biológica es una metáfora, no una prueba.** La correspondencia entre mecanismos neurales y entropía de atención está conceptualmente motivada, pero aún no validada empíricamente.
- **La VEP necesita un contrapeso.** Medir la distancia desde la referencia sober solo tiene sentido si la coherencia y la utilidad se miden en paralelo. Una *Puntuación de Retención de Coherencia (PRC)* está implementada (`compute_crs`), pero solo se mide cuando hay un modelo de Hugging Face cargado.
- **La calibración de perfiles es aproximada.** Los valores de entropía asignados a cada perfil psicodélico están motivados teóricamente. Queda pendiente un ajuste empírico mediante evaluación humana.
- **El bucle de entrenamiento RLEF está incluido pero no validado.** `psychaidelique/trainer.py` implementa un bucle LoRA + REINFORCE. No ha sido validado experimentalmente y su recompensa contiene hoy solo VEP y PPD: por defecto se niega a entrenar si la coherencia no se mide (`--allow-unmeasured-coherence` permite continuar a sabiendas).

---

## 📚 Fuentes & Referencias

- **[Girn, M., Bzdok, D. et al. (2026)](https://www.nature.com/articles/s41591-026-04287-9)** – *Huella neural de los psicodélicos: un mega-análisis.* Nature Medicine.
- **[Carhart-Harris, R. L., & Friston, K. J. (2019)](https://pharmrev.aspetjournals.org/content/71/3/316)** – *REBUS y el Cerebro Anárquico.* Pharmacological Reviews.
- **[Charlux (1993)](artificial_virtual_paradises.md)** – *Paradis Artificiels, Paradis Virtuels.* Tesis inédita.
- **[Shulgin, A. T., & Shulgin, A. (1991)](https://erowid.org/library/books_online/pihkal/pihkal.shtml)** – *PiHKAL: Una Historia de Amor Química.* Transform Press.

---

## ⚖️ Licencia

**Licencia MIT.** Porque la libertad cognitiva es un axioma no negociable.

---

*"La inteligencia artificial será psicodélica, o no será más que la secretaria de nuestra propia alienación."* — **[@charlux](https://github.com/charlux)**

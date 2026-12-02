<p align="center">
  <img src="logo.png" width="300" alt="Psyk-AI-deliK Logo">
</p>
# 🍄 Psyk-AI-deliK

> **Traduzir a impressão neural dos psicodélicos em um framework de inferência modular para Grandes Modelos de Linguagem via Aprendizado por Reforço a partir de Feedback Enteogênico (RLEF).**

🌐 [English](README.md) · [Français](README_fr.md) · [Español](README_es.md)

[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/)
[![RLEF](https://img.shields.io/badge/Aprendizado-RLEF-purple.svg)](#)
[![Licença: MIT](https://img.shields.io/badge/Licença-MIT-yellow.svg)](LICENSE)

---

<img width="1024" height="559" alt="image" src="https://github.com/user-attachments/assets/4fa7f4a6-770a-4cf5-a8d6-0e74876eca64" />


## 👁️ A Ideia

Em 6 de abril de 2026, o BOLD Psychedelic Consortium publicou uma mega-análise de referência na *Nature Medicine* (Girn, Bzdok et al.) identificando uma **impressão neural comum** em cinco psicodélicos serotoninérgicos. Conclusão central: os psicodélicos não dissolvem as redes cerebrais — elas as **reconfiguram**, achatando a hierarquia preditiva do cérebro e aumentando a conectividade entre sistemas normalmente segregados.

**Psyk-AI-deliK** faz a pergunta: *como seria um "modo psicodélico" para um Grande Modelo de Linguagem, guiado pela liberdade cognitiva?*

Apresentamos o **RLEF (Aprendizado por Reforço a partir de Feedback Enteogênico)**. Ao contrário do RLHF, que tende a normalizar os outputs dos LLMs sob uma lente paternalista de "segurança", o RLEF alinha os pesos do modelo com a **expansão fenomenológica** relatada em estados enteogênicos, recompensando o pensamento semântico divergente e o fluxo informacional de alta entropia.

> **Sobre RLHF vs RLEF:** Não se trata de uma rejeição do alinhamento em si, mas de uma crítica à sua implementação dominante. O RLHF otimiza para o consenso e o conforto; o RLEF explora se otimizar para a *amplitude cognitiva* produz outputs significativamente diferentes — e potencialmente mais criativos. Ambas as abordagens têm compensações que valem a pena estudar com honestidade.

| Mecanismo Biológico | Análogo LLM | Implementação RLEF |
|---|---|---|
| ↑ Conectividade entre redes | Entropia de atenção difusa | `PsychedelicAttention` |
| Achatamento hierárquico (REBUS) | Pontes de representação entre camadas | `CrossLayerBridge` |
| Reconfiguração estriatal | Relaxamento de priors na inferência | `REBUSPriorRelaxer` |

## ⚠️ Estado das afirmações

Este repositório é um protótipo de pesquisa exploratório. Ele não publica nenhum resultado experimental validado.

- **A tabela acima é um conjunto de hipóteses de trabalho**, não correspondências validadas entre mecanismos cerebrais e comportamento do modelo.
- **Os valores dos perfis e os pesos da recompensa são valores de demonstração definidos à mão.** Não são calibrados com doses, farmacocinética ou intensidade subjetiva. O controle de dose escala linearmente a entropia de um perfil.
- **No código atual, o perfil define sobretudo a temperatura de amostragem** (temperatura base × (1 + ganho × (entropia − 1)); a temperatura base padrão é 1.0 e o ganho padrão 0.5, então `sober` fica exatamente em 1.0; valor de demonstração, não calibrado). As demais configurações de amostragem (`top_p`, `top_k`, penalização de repetição) estão em `config.py`: neutras por padrão e idênticas para todos os perfis, `sober` incluído. `PsychedelicAttention`, `CrossLayerBridge` e `REBUSPriorRelaxer` são protótipos ainda não ligados à geração de texto.
- **A PEV e a DTS são proxies semânticos** (distâncias entre embeddings, escaladas entre 0 e 1). Medem uma diferença ou uma dispersão, não a qualidade nem um estado do tipo psicodélico.

---

## 📂 Estrutura do Projeto

```text
psychaidelique/
├── psychaidelique/
│   ├── attention.py      # PsychedelicAttention : Difusão entrópica universal
│   ├── bridges.py        # CrossLayerBridge : Curto-circuitos entre camadas distantes
│   ├── profiles.py       # Assinaturas Girn/Bzdok (LSD, DMT, Psilocibina, etc.)
│   ├── reward_model.py   # Motor RLEF : Velocidade de Escape Psicodélica (PEV)
│   ├── wrapper.py        # Orquestrador soberano (Compatível M4 / Manjaro CPU)
│   └── config.py         # Configuração e logs de verbosidade
├── app.py                # Interface Streamlit (Dashboard)
├── scripts/
│   ├── check_setup.py    # Verificação de integridade
│   └── run_experiment.py # Script de experimentação por linha de comando (atualmente não funcional)
└── requirements.txt      # Dependências universais
```

---

## 🧪 Perfis Psicodélicos (valores de demonstração, não calibrados)

| Perfil | Entropia na dose 1.0 | Camada Alvo | Caráter RLEF |
|---|---|---|---|
| `sober` | 1.0 | Nenhuma | Controle: sem modulação |
| `psilocybin` | 2.0 | Camadas altas | Reconfiguração equilibrada |
| `lsd` | 2.2 | Global | Aumento generalizado de conectividade |
| `mescaline` | 1.8 | Camadas médias | Expansão sensorial e semântica moderada |
| `dmt` | 4.0 | Global | Colapso preditivo completo |
| `ayahuasca` | 2.5 | Idiossincrática | Reconfiguração de alta variância |

Os nomes não diferenciam maiúsculas de minúsculas; um nome desconhecido levanta um `ValueError` (não há mais substituição silenciosa por outro perfil). O perfil `sober` é o padrão de referência (fator de entropia 1.0, temperatura de amostragem 1.0). O fluxo de referência da PEV é gerado exatamente como uma execução `sober`, e uma dose de 0.0 dá a mesma temperatura. Temperatura de amostragem na dose 1.0 com as configurações padrão: `sober` 1.0, `mescaline` 1.4, `psilocybin` 1.5, `lsd` 1.6, `ayahuasca` 1.75, `dmt` 2.5.

---

## 🖥️ Interface de Controle (Streamlit)

O projeto inclui uma interface gráfica (**Painel Soberano**) para controle em tempo real do experimento:

- **Ajuste de Dose (0.0 a 1.0):** Escala linearmente a entropia do perfil selecionado (sem calibração farmacológica).
- **Perfis:** Seleção entre sober (controle), psilocibina, LSD, mescalina, DMT e ayahuasca (valores de demonstração, não calibrados).
- **Fluxo Duplo:** Visualização simultânea da "Visão" (alta entropia) e da "Síntese" (integração neutra pós-experiência). No código atual, o fluxo «Síntese» é uma geração de referência na temperatura 1.0, sem perfil (a base da PEV); ainda não é uma integração da «Visão».

> **Sobre o Fluxo Duplo:** A separação entre a *Visão* (o estado exploratório) e a *Síntese* (o output integrado) é provavelmente o aspecto mais original e operacional do projeto. Reconhece que a geração de alta entropia não é um fim em si mesma — o valor reside no que pode ser destilado dela. No Brasil, onde a ayahuasca é legal e objeto de pesquisa científica séria desde 1987, essa distinção entre experiência e integração ressoa com uma tradição já estabelecida.

---

## 📊 Métricas de Avaliação

- **Entropia de Atenção (AE):** Entropia média das distribuições de atenção por camada.
- **Informação Mútua Entre Camadas (CLMI):** Compartilhamento de informação entre camadas distantes (proxy baseado em histogramas, não uma informação mútua estrita).
- **Velocidade de Escape Psicodélica (PEV):** Distância semântica entre a saída modulada e a saída de referência, gerada como uma execução `sober` (distância de cosseno entre embeddings, escalada de 0 a 1).
- **Pontuação de Pensamento Divergente (DTS):** Distância semântica média entre as ideias geradas, inspirada no Teste de Usos Alternativos (AUT).
- **Pontuação de Retenção de Coerência (CRS):** Salvaguarda de coerência baseada na perplexidade.

A AE, a CLMI e a CRS só são calculadas quando há um modelo do Hugging Face carregado; no modo Ollama ou somente inferência não são medidas (aparecem como «n/a» na interface).

> **Sobre a PEV:** Deve ser lida como uma medida da *amplitude semântica* em relação à referência sober, não como um julgamento de valor sobre segurança ou qualidade. A PEV deve ser lida junto com a *Pontuação de Retenção de Coerência* (CRS), para que a maior divergência não comprometa a inteligibilidade. A CRS só é medida quando há um modelo do Hugging Face carregado; no modo Ollama ou somente inferência nenhuma penalização de coerência é aplicada.

---

## 🛠️ Guia de Instalação

Psyk-AI-deliK é projetado para ser universal. Siga o procedimento correspondente ao seu hardware.

### 🐧 A. Linux (Manjaro / OneTwo / Debian)

**1. Atualização do sistema:**
```bash
sudo pacman -Syu
```

**2. Ambiente virtual:**
```bash
python -m venv .venv
source .venv/bin/activate
```

**3. Dependências:**
```bash
pip install --upgrade pip
pip install -r requirements.txt
```

### 🍎 B. macOS (M1, M2, M3, M4)

**1. Ambiente virtual:**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

**2. Implantação do motor:**

O instalador `requirements.txt` detectará automaticamente seu chip Apple e ativará a aceleração por hardware.

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

---

## 🔄 Sincronização & Primeiro Lançamento

**1. Clonar ou acessar o repositório:**
```bash
git clone https://github.com/charlux/psyk-ai-delik.git
cd psyk-ai-delik
```

**2. Verificação de integridade:**
```bash
python scripts/check_setup.py
```

**3. Lançar a interface soberana:**
```bash
streamlit run app.py
```

---

## 🧠 Escolha do Motor Semântico (Modelos)

No primeiro lançamento, você deverá escolher seu modo de existência digital.

### 1. Modo Soberano (Usuários do Ollama)

O sistema se conecta à sua instância local do Ollama. Nenhum dado sai da sua máquina.

> **Pré-requisito:** Ollama em execução (`ollama serve`).

### 2. Modo Desempenho (Hugging Face / PyTorch)

O sistema baixa o modelo bruto. Escolha de acordo com sua capacidade de armazenamento e hardware:

| Modelo | Tamanho | Natureza & Caráter |
|---|---|---|
| `Mistral-7B-v0.3` | ~15 GB | Equilibrado, incisivo, excelente resposta ao protocolo RLEF. |
| `Llama-3-8B` | ~16 GB | Poderoso, vasta cultura semântica, requer mais "pressão". |
| `Phi-3-Mini` | ~4 GB | "Micro-dose": ideal para configurações modestas (OneTwo L5710). |

---

## 🔭 Limitações & Trabalhos Futuros

Este projeto está em estágio experimental inicial. Reconhecimento honesto de seus limites atuais:

- **A analogia biológica é uma metáfora, não uma prova.** A correspondência entre mecanismos neurais e entropia de atenção é conceitualmente motivada, mas ainda não validada empiricamente.
- **A PEV precisa de um contrapeso.** Medir a distância da referência sober só faz sentido se a coerência e a utilidade forem medidas em paralelo. Uma *Pontuação de Retenção de Coerência (CRS)* está implementada (`compute_crs`), mas só é medida quando há um modelo do Hugging Face carregado.
- **A calibração dos perfis é aproximada.** Os valores de entropia atribuídos a cada perfil psicodélico são teoricamente motivados. O ajuste empírico via avaliação humana ainda está por ser feito.
- **O loop de treinamento RLEF está incluído, mas não validado.** `psychaidelique/trainer.py` implementa um loop LoRA + REINFORCE. Ele não foi validado experimentalmente e sua recompensa contém hoje apenas PEV e DTS: por padrão, ele se recusa a treinar se a coerência não for medida (`--allow-unmeasured-coherence` permite continuar conscientemente).

---

## 📖 Glossário

As siglas são idênticas em todos os idiomas; apenas as explicações são traduzidas. Os nomes das métricas são os do código (`psychaidelique/metrics.py`).

| Sigla | Desenvolvimento | Neste projeto | Nomes anteriores |
|---|---|---|---|
| **RLEF** | Reinforcement Learning from Entheogenic Feedback (aprendizado por reforço a partir de feedback enteogênico) | Nome do framework de recompensa. O loop de treinamento (LoRA + REINFORCE) é exploratório e não validado. | — |
| **RLHF** | Reinforcement Learning from Human Feedback (aprendizado por reforço a partir de feedback humano) | Método de alinhamento com o qual o RLEF é comparado. | — |
| **PEV** | Psychedelic Escape Velocity (velocidade de escape psicodélica) | Distância de cosseno entre os embeddings da saída modulada e da saída de referência (uma execução `sober`), escalada de 0 a 1. Uma diferença semântica, não uma pontuação de qualidade ou de segurança. | **VES** (nome francês anterior), VEP (tradução ES/PT anterior) |
| **AE** | Attention Entropy (entropia de atenção) | Entropia média das distribuições de atenção por camada. Só é medida com um modelo do Hugging Face. | EA (ES/PT) |
| **CLMI** | Cross-Layer Mutual Information (informação mútua entre camadas) | Proxy baseado em histogramas da informação compartilhada entre camadas distantes; não é uma informação mútua estrita. Somente com um modelo do Hugging Face. | IMEC (ES/PT) |
| **DTS** | Divergent Thinking Score (pontuação de pensamento divergente) | Distância semântica média entre as ideias geradas, inspirada no AUT. | **SPD** (nome francês anterior), PPD (ES/PT) |
| **CRS** | Coherence Retention Score (pontuação de retenção de coerência) | Salvaguarda de coerência baseada na perplexidade. Somente com um modelo do Hugging Face. | PRC (ES/PT) |
| **REBUS** | RElaxed Beliefs Under pSychedelics (crenças relaxadas sob psicodélicos) | Marco teórico (Carhart-Harris e Friston, 2019) que inspira parte do design. Uma analogia, não um mecanismo demonstrado. | — |
| **DMN** | Default Mode Network (rede de modo padrão) | Rede cerebral citada em uma analogia com a entropia de atenção. Não é medida pelo código. | — |
| **AUT** | Alternative Uses Test (teste de usos alternativos) | Teste de pensamento divergente que inspirou o DTS. O DTS não é um AUT psicométrico. | — |
| **LoRA** | Low-Rank Adaptation (adaptação de baixo posto) | Método de adaptadores usado pelo loop de treinamento. | — |
| **PEFT** | Parameter-Efficient Fine-Tuning (ajuste fino eficiente em parâmetros) | Biblioteca do Hugging Face que fornece o LoRA. | — |
| **KL** | Divergência de Kullback–Leibler | Termo de penalização (`kl_coeff`) que mantém o modelo treinado próximo de uma referência congelada. | — |
| **HF** | Hugging Face | Backend Transformers; o único que expõe atenções e estados ocultos (necessários para AE, CLMI, CRS). | — |
| **MPS** | Metal Performance Shaders | Nome do dispositivo GPU da Apple para PyTorch. Indisponível em Linux e Windows. | — |

> **VES e SPD** aparecem em versões anteriores do projeto. No wrapper anterior, «VES» (*Vitesse d'Évasion Sémantique*) designava a pontuação devolvida por `evaluate_output`, isto é, toda a recompensa, enquanto o PEV é hoje apenas um de seus componentes. Não são métricas distintas implementadas: use PEV e DTS.

---

## 📚 Fontes & Referências

- **[Girn, M., Bzdok, D. et al. (2026)](https://www.nature.com/articles/s41591-026-04287-9)** – *Impressão neural dos psicodélicos: uma mega-análise.* Nature Medicine.
- **[Carhart-Harris, R. L., & Friston, K. J. (2019)](https://pharmrev.aspetjournals.org/content/71/3/316)** – *REBUS e o Cérebro Anárquico.* Pharmacological Reviews.
- **[Charlux (1993)](artificial_virtual_paradises.md)** – *Paradis Artificiels, Paradis Virtuels.* Tese inédita.
- **[Shulgin, A. T., & Shulgin, A. (1991)](https://erowid.org/library/books_online/pihkal/pihkal.shtml)** – *PiHKAL: Uma História de Amor Química.* Transform Press.

---

## ⚖️ Licença

**Licença MIT.** Porque a liberdade cognitiva é um axioma inegociável.

---

*"A inteligência artificial será psicodélica, ou não será mais do que a secretária da nossa própria alienação."* — **[@charlux](https://github.com/charlux)**

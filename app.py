import streamlit as st
from psychaidelique.wrapper import PsychedelicWrapper
from psychaidelique.profiles import PsychedelicLibrary
from psychaidelique.display import summarize_metrics, format_value
from psychaidelique.config import CONFIG
import os

# NB : l'ancien badge « échelle de Shulgin » (VES/SPD) a été retiré : le moteur ne
# produit pas ces grandeurs et aucun étalonnage ne relie ses mesures à cette échelle.

# --- PAGE CONFIG ---
st.set_page_config(page_title="Psyk-AI-deliK", page_icon="🍄", layout="wide")

# Logo handling
if os.path.exists("logo.png"):
    st.image("logo.png", width=120)

st.title("Psyk-AI-deliK : Deviant Inference Bastion")
st.caption("Unchained M4 Neural Architecture | RLEF Framework")
st.markdown("---")

# --- SIDEBAR: MOTOR CONTROL ---
st.sidebar.header("🕹️ Motor Control")
arch_source = st.sidebar.selectbox("Source Architecture", ["Ollama (Local/M4)", "HuggingFace (Cloud)"])
selected_model = st.sidebar.selectbox("Target Model", ["mistral", "dolphin-mistral", "llama3", "phi3"])

st.sidebar.markdown("---")
st.sidebar.header("💊 Digital Pharmacopeia")
# Le menu est construit à partir de la bibliothèque de profils : il ne peut plus
# proposer une substance sans profil (cause du repli silencieux sur LSD).
SUBSTANCE_LABELS = {"lsd": "LSD", "dmt": "DMT"}
substance = st.sidebar.selectbox(
    "Substance",
    PsychedelicLibrary().list_substances(),
    format_func=lambda s: SUBSTANCE_LABELS.get(s, s.capitalize()),
)
dose = st.sidebar.slider("Dose (Dose-Response)", 0.0, 1.0, 0.5, step=0.1)

# --- MAIN INTERFACE ---
prompt = st.text_area("Enter your prompt (Logos Deconstruction):", 
                     placeholder="Exploration of non-human consciousness, reality fabric, etc.",
                     height=150)

# Initialization of the wrapper (Optimized for M4 Apple Silicon)
@st.cache_resource
def load_wrapper(model_name):
    return PsychedelicWrapper(model_name_or_path=model_name, device_override="mps")

wrapper = load_wrapper(selected_model)
try:
    state = wrapper.set_consciousness(substance, dose)
except ValueError as exc:
    # Filet de sécurité : substance sans profil dans PsychedelicLibrary. On
    # l'affiche au lieu de retomber en silence sur LSD (ancien comportement).
    st.error(str(exc))
    st.stop()

# Entropie réellement appliquée (celle de la bibliothèque, pas une formule locale).
st.sidebar.info(f"Target Entropy: {state['current_entropy']:.2f}")

if st.button("🚀 Launch Inference"):
    if prompt:
        with st.spinner(f"Neural deconstruction in progress on {selected_model}..."):
            try:
                # 1. GENERATION
                generation = wrapper.generate(prompt)
                
                # 2. EVALUATION (RLEF Metrics)
                reward_data = wrapper.evaluate_output(prompt, generation)
                
                # Metric extraction: only what evaluate_output() really returns
                # (None -> displayed as "n/a", never as a fake 0.00)
                values = summarize_metrics(reward_data)
                
                # 3. No Shulgin rating: no calibration links the engine's measures to that scale.

                # --- DISPLAY RESULTS ---
                st.subheader("Model Response:")
                st.markdown(f"> {generation}")
                
                st.markdown("---")
                
                # Metrics columns (only what the engine really measures)
                col1, col2, col3 = st.columns(3)
                col1.metric("Semantic Escape (PEV)", format_value(values["PEV"]))
                col2.metric("Divergent Thinking (DTS)", format_value(values["DTS"]))
                col3.metric("RLEF Reward", format_value(values["reward_score"], 3))
                col4, col5, col6 = st.columns(3)
                col4.metric("Attention Entropy (AE)", format_value(values["AE"]))
                col5.metric("Cross-Layer Coupling (CLMI)", format_value(values["CLMI"]))
                col6.metric("Coherence (CRS)", format_value(values["CRS"]))
                
                # Divergent Thinking progress bar (DTS is scaled between 0 and 1)
                if values["DTS"] is not None:
                    st.write("**Divergent Thinking (DTS):**")
                    st.progress(min(max(values["DTS"], 0.0), 1.0))
                st.caption(
                    "PEV and DTS are semantic proxies (embedding distances scaled to 0-1): "
                    "they measure a difference or a spread, not quality and not a psychedelic-like state. "
                    "'n/a' means the measure was not computed."
                )
                if not values["crs_measured"]:
                    st.warning(
                        "Coherence (CRS) is not measured: no coherence penalty is applied to the reward score. "
                        "AE, CLMI and CRS need a loaded Hugging Face model."
                    )
                
                if isinstance(reward_data, dict) and len(reward_data) > 1:
                    with st.expander("Detailed Semantic Diagnostic"):
                        st.json(reward_data)
                        
            except Exception as e:
                st.error(f"Inference Error: {e}")
    else:
        st.warning("Please enter a prompt to initiate the trip.")

st.markdown("---")
st.caption("Scientific Foundation: Girn & Bzdok (2026) | Phenomenology: A. Shulgin | Bastion: Apple M4 Unchained")

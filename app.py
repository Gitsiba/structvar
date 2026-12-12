"""Interactive Streamlit + py3Dmol 3D dashboard for StructVar."""

from __future__ import annotations

import py3Dmol
import streamlit as st
from stmol import showmol

from structvar.predictor import StructVarPredictor
from structvar.structure_features import fetch_alphafold_cif

st.set_page_config(page_title="StructVar | Zero-Shot 3D Variant Predictor", layout="wide")

st.title("StructVar: Zero-Shot 3D Structural Variant Effect Predictor")
st.markdown(
    "Fuses **Meta ESM-2** masked marginal log-likelihood ratios with **AlphaFold 3D microenvironment** "
    "geometry (pLDDT, SASA, 10 Å contact density, salt bridges, and side-chain physicochemical shifts)."
)

with st.sidebar:
    st.header("Variant Input")
    uniprot_id = st.text_input("UniProt ID", value="P04637", help="e.g., P04637 (TP53), P38398 (BRCA1)")
    mutation = st.text_input("Missense Mutation (HGVS)", value="R175H", help="e.g., R175H, R273H, P72R")
    model_name = st.selectbox(
        "ESM-2 Checkpoint",
        options=["esm2_t12_35M_UR50D", "esm2_t33_650M_UR50D"],
        index=0,
        help="35M runs in seconds on CPU; 650M provides deeper evolutionary representations.",
    )
    run_btn = st.button("Predict Pathogenicity", type="primary", use_container_width=True)

    st.divider()
    st.caption("Quick Presets (TP53 / P04637):")
    st.code("R175H  # Pathogenic (Zn-loop salt bridge)\nR273H  # Pathogenic (Core salt bridges)\nP72R   # Benign (Disordered loop)\nV217M  # Benign (Conservative core)")


@st.cache_resource
def load_predictor(selected_model: str) -> StructVarPredictor:
    return StructVarPredictor(model_name=selected_model, cache_dir="./cache")


def render_3d_structure(cif_text: str, pos_1idx: int) -> None:
    view = py3Dmol.view(width=620, height=460)
    view.addModel(cif_text, "cif")
    # Color cartoon by AlphaFold pLDDT confidence stored in B-factor
    view.setStyle({"cartoon": {"colorscheme": {"prop": "b", "gradient": "roygb", "min": 50, "max": 95}}})
    # Highlight 10A microenvironment neighbors as translucent sticks
    view.addStyle(
        {"within": {"distance": 10.0, "sel": {"resi": pos_1idx}}},
        {"stick": {"colorscheme": "lightgreyCarbon", "radius": 0.12, "opacity": 0.75}},
    )
    # Highlight target mutated residue as bright crimson spheres + sticks
    view.addStyle(
        {"resi": pos_1idx},
        {"sphere": {"color": "#e63946", "scale": 0.55}, "stick": {"color": "#e63946", "radius": 0.28}},
    )
    view.zoomTo({"resi": pos_1idx})
    showmol(view, height=460, width=620)


if run_btn or uniprot_id:
    try:
        with st.spinner(f"Running ESM-2 + AlphaFold structural analysis for {uniprot_id} {mutation}..."):
            predictor = load_predictor(model_name)
            pred = predictor.predict_protein_variant(uniprot_id.strip(), mutation.strip())
            cif_path = fetch_alphafold_cif(uniprot_id.strip(), cache_dir="./cache")
            cif_text = cif_path.read_text(encoding="utf-8")

        col1, col2 = st.columns([1.05, 1.15], gap="large")

        with col1:
            st.subheader(f"Prediction: {pred.uniprot_id} — {pred.mutation}")
            m1, m2, m3 = st.columns(3)
            m1.metric("Classification", pred.classification)
            m2.metric("Pathogenicity Prob", f"{pred.pathogenicity_prob:.1%}")
            m3.metric("Composite Score", f"{pred.composite_score:.2f}")

            st.markdown("#### Evolutionary vs. Structural Breakdown")
            b1, b2 = st.columns(2)
            b1.metric("ESM-2 Masked LLR", f"{pred.esm2_llr:.4f}", help="More negative = evolutionarily forbidden")
            b2.metric("3D Structural Penalty", f"{pred.structural_penalty:.4f}", help="Higher = severe core/electrostatic disruption")

            st.markdown("#### 3D Microenvironment Features")
            feat_rows = {
                "AlphaFold pLDDT Confidence": f"{pred.features.plddt:.1f} / 100",
                "Relative SASA (rSASA)": f"{pred.features.rsasa:.3f} ({'Buried' if pred.features.rsasa < 0.2 else 'Exposed'})",
                "10 Å Cβ Contact Density": f"{pred.features.contacts_10a} neighbors",
                "Disrupted Salt Bridges (≤4.0 Å)": str(pred.features.salt_bridges),
                "Side-Chain H-Bond Contacts (≤3.5 Å)": str(pred.features.sidechain_hbonds),
                "Δ Side-Chain Volume": f"{pred.features.delta_volume:+.1f} Å³",
                "Δ Hydropathy (Kyte-Doolittle)": f"{pred.features.delta_hydropathy:+.1f}",
                "Δ Formal Charge (pH 7.4)": f"{pred.features.delta_charge:+.1f}",
            }
            st.table([{"Feature": k, "Value": v} for k, v in feat_rows.items()])

        with col2:
            st.subheader("AlphaFold 3D Microenvironment (10 Å Shell)")
            pos_num = int("".join(ch for ch in pred.mutation if ch.isdigit()))
            render_3d_structure(cif_text, pos_num)
            st.caption(
                "Ribbon colored by AlphaFold pLDDT (blue = >90 high confidence, red = <50 disordered). "
                "Red sphere = mutated residue; sticks = neighboring residues within 10 Å."
            )

    except Exception as exc:
        st.error(f"Error analyzing variant: {exc}")

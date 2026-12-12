"""Generates ROC-AUC & feature space benchmark plots on a curated TP53 ClinVar panel."""

from __future__ import annotations

from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve

from structvar.predictor import StructVarPredictor

# Curated 14-variant TP53 ClinVar ground-truth set (7 Pathogenic hotspots, 7 Benign polymorphisms)
TP53_PANEL = [
    ("P04637", "R175H", 1),
    ("P04637", "G245S", 1),
    ("P04637", "R249S", 1),
    ("P04637", "R273H", 1),
    ("P04637", "R282W", 1),
    ("P04637", "Y220C", 1),
    ("P04637", "C176F", 1),
    ("P04637", "P72R", 0),
    ("P04637", "V217M", 0),
    ("P04637", "R213Q", 0),
    ("P04637", "P47S", 0),
    ("P04637", "D49H", 0),
    ("P04637", "N235S", 0),
    ("P04637", "G360A", 0),
]


def main() -> None:
    predictor = StructVarPredictor(model_name="esm2_t12_35M_UR50D", cache_dir="./cache")
    records = []
    for uid, mut, label in TP53_PANEL:
        pred = predictor.predict_protein_variant(uid, mut)
        row = pred.to_flat_dict()
        row["label"] = label
        records.append(row)

    df = pd.DataFrame(records)
    df.to_csv("data/sample/tp53_benchmark_results.tsv", sep="\t", index=False)

    y_true = df["label"].values
    seq_only_scores = -df["esm2_llr"].values
    fused_scores = df["composite_score"].values

    auc_seq = roc_auc_score(y_true, seq_only_scores)
    auc_fused = roc_auc_score(y_true, fused_scores)

    fpr_seq, tpr_seq, _ = roc_curve(y_true, seq_only_scores)
    fpr_fus, tpr_fus, _ = roc_curve(y_true, fused_scores)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), dpi=160)

    # Panel A: ROC Curve
    axes[0].plot(fpr_fus, tpr_fus, color="#e63946", lw=2.5, label=f"StructVar (ESM-2 + 3D) AUC = {auc_fused:.3f}")
    axes[0].plot(fpr_seq, tpr_seq, color="#457b9d", lw=2.0, linestyle="--", label=f"ESM-2 Sequence Only AUC = {auc_seq:.3f}")
    axes[0].plot([0, 1], [0, 1], color="gray", lw=1, linestyle=":")
    axes[0].set_title("TP53 ClinVar Zero-Shot ROC Curve", fontsize=11, fontweight="bold")
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate")
    axes[0].legend(loc="lower right", frameon=True)
    axes[0].grid(alpha=0.25)

    # Panel B: 2D Decision Space (Evolutionary LLR vs 3D Structural Penalty)
    colors = ["#e63946" if y == 1 else "#2a9d8f" for y in y_true]
    axes[1].scatter(-df["esm2_llr"], df["structural_penalty"], c=colors, s=75, edgecolors="black", alpha=0.9)
    for _, r in df.iterrows():
        axes[1].annotate(r["mutation"], (-r["esm2_llr"] + 0.08, r["structural_penalty"] + 0.05), fontsize=8)
    axes[1].set_title("Evolutionary vs. 3D Structural Separation", fontsize=11, fontweight="bold")
    axes[1].set_xlabel("-ESM-2 Masked LLR (Sequence Constraint)")
    axes[1].set_ylabel("3D Structural Disruption Penalty")
    axes[1].grid(alpha=0.25)

    Path("assets").mkdir(exist_ok=True)
    plt.tight_layout()
    plt.savefig("assets/tp53_benchmark.png")
    print(f"Saved assets/tp53_benchmark.png | Seq-Only AUC: {auc_seq:.3f} -> StructVar AUC: {auc_fused:.3f}")


if __name__ == "__main__":
    main()

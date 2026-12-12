"""Zero-shot fusion predictor combining ESM-2 LLR and 3D AlphaFold structural features."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from pathlib import Path
import re

from structvar.mapping import map_snv_to_uniprot
from structvar.sequence_scorer import ESM2SequenceScorer
from structvar.structure_features import (
    StructuralFeatures,
    extract_features_from_cif,
    fetch_alphafold_cif,
)

HGVS_P_RE = re.compile(r"^([A-Z])(\d+)([A-Z])$")


@dataclass(frozen=True)
class VariantPrediction:
    uniprot_id: str
    mutation: str
    esm2_llr: float
    structural_penalty: float
    composite_score: float
    pathogenicity_prob: float
    classification: str
    features: StructuralFeatures

    def to_flat_dict(self) -> dict:
        base = {
            "uniprot_id": self.uniprot_id,
            "mutation": self.mutation,
            "esm2_llr": self.esm2_llr,
            "structural_penalty": self.structural_penalty,
            "composite_score": self.composite_score,
            "pathogenicity_prob": self.pathogenicity_prob,
            "classification": self.classification,
        }
        base.update(asdict(self.features))
        return base


def calibrate_pathogenicity(
    esm2_llr: float,
    features: StructuralFeatures,
    struct_weight: float = 2.5,
    midpoint: float = 4.2,
    slope: float = 0.85,
) -> tuple[float, float, str]:
    """Fuses evolutionary LLR with 3D structural disruption into a calibrated [0, 1] probability."""
    penalty = features.structural_disruption_penalty()
    # More negative LLR = higher pathogenicity; structural penalty amplifies buried/charged hits
    composite = -esm2_llr + (struct_weight * penalty)
    prob = 1.0 / (1.0 + math.exp(-slope * (composite - midpoint)))

    if prob >= 0.65:
        label = "Likely Pathogenic"
    elif prob <= 0.35:
        label = "Likely Benign"
    else:
        label = "VUS / Ambiguous"

    return round(composite, 4), round(prob, 4), label


class StructVarPredictor:
    """End-to-end zero-shot variant pathogenicity predictor."""

    def __init__(
        self,
        model_name: str = "esm2_t33_650M_UR50D",
        cache_dir: str | Path = "./cache",
    ) -> None:
        self.cache_dir = Path(cache_dir)
        self.scorer = ESM2SequenceScorer(model_name=model_name, cache_dir=self.cache_dir)

    def predict_protein_variant(self, uniprot_id: str, mutation: str) -> VariantPrediction:
        match = HGVS_P_RE.match(mutation.strip().upper())
        if not match:
            raise ValueError(f"Invalid mutation '{mutation}'. Expected format like 'R175H'.")

        wt_aa, pos_str, mt_aa = match.groups()
        pos_1idx = int(pos_str)

        seq = self.scorer.fetch_uniprot_sequence(uniprot_id)
        cif_path = fetch_alphafold_cif(uniprot_id, cache_dir=self.cache_dir)

        llr = self.scorer.score_variants_on_sequence(seq, [(pos_1idx, wt_aa, mt_aa)])[0]
        feats = extract_features_from_cif(cif_path, pos_1idx, wt_aa, mt_aa)
        composite, prob, label = calibrate_pathogenicity(llr, feats)

        return VariantPrediction(
            uniprot_id=uniprot_id,
            mutation=f"{wt_aa}{pos_1idx}{mt_aa}",
            esm2_llr=llr,
            structural_penalty=feats.structural_disruption_penalty(),
            composite_score=composite,
            pathogenicity_prob=prob,
            classification=label,
            features=feats,
        )

    def predict_genomic_snv(self, chrom: str, pos: int, ref: str, alt: str) -> VariantPrediction:
        mapped = map_snv_to_uniprot(chrom, pos, ref, alt)
        if mapped is None:
            raise ValueError(f"No canonical UniProt missense mapping found for {chrom}:{pos} {ref}>{alt}")
        return self.predict_protein_variant(mapped.uniprot_id, mapped.hgvs_p)

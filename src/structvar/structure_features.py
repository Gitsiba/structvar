"""3D AlphaFold structural microenvironment feature extraction."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import numpy as np
from Bio.PDB import MMCIFParser, ShrakeRupley
from Bio.PDB.alphafold_db import download_cif_for, get_predictions
from Bio.PDB.Residue import Residue

# Tien et al. (2013) theoretical max SASA (Angstrom^2) for 1-letter amino acids
MAX_SASA: dict[str, float] = {
    "A": 129.0, "R": 274.0, "N": 195.0, "D": 193.0, "C": 167.0,
    "E": 223.0, "Q": 225.0, "G": 104.0, "H": 224.0, "I": 197.0,
    "L": 201.0, "K": 236.0, "M": 224.0, "F": 240.0, "P": 159.0,
    "S": 155.0, "T": 172.0, "W": 285.0, "Y": 263.0, "V": 174.0,
}

# Side-chain van der Waals volume (Angstrom^3)
AA_VOLUME: dict[str, float] = {
    "G": 60.1, "A": 88.6, "S": 89.0, "C": 108.5, "D": 111.1,
    "P": 112.7, "N": 114.1, "T": 116.1, "E": 138.4, "V": 140.0,
    "Q": 143.8, "H": 153.2, "M": 162.9, "I": 166.7, "L": 166.7,
    "K": 168.6, "R": 173.4, "F": 189.9, "Y": 193.6, "W": 227.8,
}

# Kyte-Doolittle hydropathy index
AA_HYDROPATHY: dict[str, float] = {
    "I": 4.5, "V": 4.2, "L": 3.8, "F": 2.8, "C": 2.5,
    "M": 1.9, "A": 1.8, "G": -0.4, "T": -0.7, "S": -0.8,
    "W": -0.9, "Y": -1.3, "P": -1.6, "H": -3.2, "E": -3.5,
    "Q": -3.5, "D": -3.5, "N": -3.5, "K": -3.9, "R": -4.5,
}

# Physiological formal side-chain charge at pH 7.4
AA_CHARGE: dict[str, float] = {
    "D": -1.0, "E": -1.0, "K": 1.0, "R": 1.0, "H": 0.1,
}

BACKBONE_ATOMS = {"N", "CA", "C", "O", "OXT"}
POS_RESIDUES = {"ARG", "LYS"}
NEG_RESIDUES = {"ASP", "GLU"}


@dataclass(frozen=True)
class StructuralFeatures:
    plddt: float
    sasa: float
    rsasa: float
    contacts_10a: int
    salt_bridges: int
    sidechain_hbonds: int
    delta_volume: float
    delta_hydropathy: float
    delta_charge: float

    def structural_disruption_penalty(self) -> float:
        """Computes a zero-shot biophysical disruption score (>= 0)."""
        conf = self.plddt / 100.0
        burial = max(0.0, 1.0 - self.rsasa)
        packing_density = min(1.5, self.contacts_10a / 15.0)

        # 1. Steric clash or core cavity penalty scaled by burial & packing density
        steric_term = burial * packing_density * (abs(self.delta_volume) / 60.0)

        # 2. Buried salt bridge & electrostatic neutralization/inversion penalty
        salt_bridge_loss = (
            self.salt_bridges * abs(self.delta_charge) * (0.75 + 0.75 * burial)
        )
        charge_burial_term = abs(self.delta_charge) * (burial ** 2) * 0.6

        # 3. Side-chain hydrogen bond network disruption
        hbond_term = (
            0.30 * self.sidechain_hbonds * burial * (1.0 if abs(self.delta_hydropathy) > 1.5 else 0.4)
        )

        return round(conf * (steric_term + salt_bridge_loss + charge_burial_term + hbond_term), 4)


def fetch_alphafold_cif(uniprot_id: str, cache_dir: str | Path = "./cache") -> Path:
    """Downloads (or returns cached) AlphaFold mmCIF structure for a UniProt ID."""
    cache_path = Path(cache_dir)
    cache_path.mkdir(parents=True, exist_ok=True)
    cached_files = list(cache_path.glob(f"AF-{uniprot_id}-F1-model_*.cif"))
    if cached_files:
        return cached_files[0]

    predictions = list(get_predictions(uniprot_id))
    if not predictions:
        raise ValueError(f"No AlphaFold prediction found for UniProt ID: {uniprot_id}")
    return Path(download_cif_for(predictions[0], directory=str(cache_path)))


def _count_salt_bridges_and_hbonds(
    target_res: Residue, all_residues: list[Residue]
) -> tuple[int, int]:
    """Counts side-chain salt bridges (<=4.0 A) and polar H-bond contacts (<=3.5 A)."""
    target_sc_polar = [
        atom
        for atom in target_res
        if atom.get_name() not in BACKBONE_ATOMS and atom.element in {"N", "O", "S"}
    ]
    if not target_sc_polar:
        return 0, 0

    target_name = target_res.get_resname().strip()
    salt_bridges = 0
    hbonds = 0

    for other in all_residues:
        if other.id[1] == target_res.id[1]:
            continue
        other_name = other.get_resname().strip()
        other_polar = [atom for atom in other if atom.element in {"N", "O", "S"}]
        if not other_polar:
            continue

        min_dist = min(
            float(np.linalg.norm(a1.get_coord() - a2.get_coord()))
            for a1 in target_sc_polar
            for a2 in other_polar
        )

        is_oppositely_charged = (
            (target_name in POS_RESIDUES and other_name in NEG_RESIDUES)
            or (target_name in NEG_RESIDUES and other_name in POS_RESIDUES)
        )
        if is_oppositely_charged and min_dist <= 4.0:
            salt_bridges += 1
        elif min_dist <= 3.5:
            hbonds += 1

    return salt_bridges, hbonds


def extract_features_from_cif(
    cif_path: str | Path,
    pos_1idx: int,
    wt_aa: str,
    mt_aa: str,
) -> StructuralFeatures:
    """Parses an mmCIF structure and extracts microenvironment features at `pos_1idx`."""
    parser = MMCIFParser(QUIET=True)
    structure = parser.get_structure("protein", str(cif_path))
    model = structure[0]
    chain = next(model.get_chains())

    sr = ShrakeRupley()
    sr.compute(model, level="R")

    standard_residues = [res for res in chain if res.id[0] == " "]
    target_res = next((r for r in standard_residues if r.id[1] == pos_1idx), None)
    if target_res is None:
        raise ValueError(f"Residue {pos_1idx} not found in structure {cif_path}")

    plddt = float(np.mean([atom.get_bfactor() for atom in target_res]))
    sasa = float(target_res.sasa)
    rsasa = min(1.0, sasa / MAX_SASA.get(wt_aa.upper(), 200.0))

    target_anchor = "CB" if "CB" in target_res else "CA"
    target_coord = target_res[target_anchor].get_coord()
    contacts_10a = 0
    for res in standard_residues:
        if res.id[1] == pos_1idx:
            continue
        anchor = "CB" if "CB" in res else "CA"
        if anchor in res:
            dist = float(np.linalg.norm(target_coord - res[anchor].get_coord()))
            if dist <= 10.0:
                contacts_10a += 1

    salt_bridges, sidechain_hbonds = _count_salt_bridges_and_hbonds(
        target_res, standard_residues
    )

    wt_u, mt_u = wt_aa.upper(), mt_aa.upper()
    delta_vol = AA_VOLUME[mt_u] - AA_VOLUME[wt_u]
    delta_hyd = AA_HYDROPATHY[mt_u] - AA_HYDROPATHY[wt_u]
    delta_chg = AA_CHARGE.get(mt_u, 0.0) - AA_CHARGE.get(wt_u, 0.0)

    return StructuralFeatures(
        plddt=round(plddt, 2),
        sasa=round(sasa, 2),
        rsasa=round(rsasa, 4),
        contacts_10a=contacts_10a,
        salt_bridges=salt_bridges,
        sidechain_hbonds=sidechain_hbonds,
        delta_volume=round(delta_vol, 2),
        delta_hydropathy=round(delta_hyd, 2),
        delta_charge=round(delta_chg, 2),
    )

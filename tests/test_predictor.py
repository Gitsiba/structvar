from structvar.predictor import calibrate_pathogenicity
from structvar.structure_features import StructuralFeatures


def test_calibrate_pathogenicity_separates_pathogenic_and_benign():
    buried_severe = StructuralFeatures(
        plddt=96.0,
        sasa=4.5,
        rsasa=0.02,
        contacts_10a=18,
        salt_bridges=1,
        sidechain_hbonds=2,
        delta_volume=-65.0,
        delta_hydropathy=-2.1,
        delta_charge=-2.0,
    )
    _, prob_path, label_path = calibrate_pathogenicity(esm2_llr=-7.5, features=buried_severe)
    assert prob_path > 0.90
    assert label_path == "Likely Pathogenic"

    surface_mild = StructuralFeatures(
        plddt=42.0,
        sasa=165.0,
        rsasa=0.85,
        contacts_10a=3,
        salt_bridges=0,
        sidechain_hbonds=0,
        delta_volume=8.0,
        delta_hydropathy=0.3,
        delta_charge=0.0,
    )
    _, prob_benign, label_benign = calibrate_pathogenicity(esm2_llr=-0.4, features=surface_mild)
    assert prob_benign < 0.15
    assert label_benign == "Likely Benign"

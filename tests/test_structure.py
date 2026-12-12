from structvar.structure_features import extract_features_from_cif


SYNTHETIC_CIF = """data_test
#
loop_
_atom_site.group_PDB
_atom_site.id
_atom_site.type_symbol
_atom_site.label_atom_id
_atom_site.label_alt_id
_atom_site.label_comp_id
_atom_site.label_asym_id
_atom_site.label_entity_id
_atom_site.label_seq_id
_atom_site.pdbx_PDB_ins_code
_atom_site.Cartn_x
_atom_site.Cartn_y
_atom_site.Cartn_z
_atom_site.occupancy
_atom_site.B_iso_or_equiv
_atom_site.pdbx_formal_charge
_atom_site.auth_seq_id
_atom_site.auth_comp_id
_atom_site.auth_asym_id
_atom_site.auth_atom_id
_atom_site.pdbx_PDB_model_num
ATOM 1 N  N   . ARG A 1 1 ? 0.000 0.000 0.000 1.00 95.00 ? 1 ARG A N   1
ATOM 2 C  CA  . ARG A 1 1 ? 1.458 0.000 0.000 1.00 95.00 ? 1 ARG A CA  1
ATOM 3 C  C   . ARG A 1 1 ? 2.009 1.420 0.000 1.00 95.00 ? 1 ARG A C   1
ATOM 4 O  O   . ARG A 1 1 ? 1.251 2.390 0.000 1.00 95.00 ? 1 ARG A O   1
ATOM 5 C  CB  . ARG A 1 1 ? 1.988 -0.760 -1.210 1.00 95.00 ? 1 ARG A CB  1
ATOM 6 N  NH1 . ARG A 1 1 ? 4.500 -1.000 -2.000 1.00 95.00 ? 1 ARG A NH1 1
ATOM 7 N  N   . ASP A 1 2 ? 7.000 0.000 0.000 1.00 92.00 ? 2 ASP A N   1
ATOM 8 C  CA  . ASP A 1 2 ? 7.500 1.200 0.000 1.00 92.00 ? 2 ASP A CA  1
ATOM 9 C  C   . ASP A 1 2 ? 8.800 1.200 0.000 1.00 92.00 ? 2 ASP A C   1
ATOM 10 O O   . ASP A 1 2 ? 9.300 0.100 0.000 1.00 92.00 ? 2 ASP A O   1
ATOM 11 C CB  . ASP A 1 2 ? 6.800 1.800 -1.200 1.00 92.00 ? 2 ASP A CB  1
ATOM 12 O OD1 . ASP A 1 2 ? 4.800 -1.000 -2.000 1.00 92.00 ? 2 ASP A OD1 1
#
"""


def test_extract_features_detects_salt_bridge(tmp_path):
    cif_file = tmp_path / "mini.cif"
    cif_file.write_text(SYNTHETIC_CIF)

    feats = extract_features_from_cif(cif_file, pos_1idx=1, wt_aa="R", mt_aa="E")
    assert feats.plddt == 95.0
    assert feats.salt_bridges == 1
    assert feats.contacts_10a == 1
    assert feats.delta_charge == -2.0
    assert feats.structural_disruption_penalty() > 0.4

from structvar.mapping import parse_vep_response, parse_vcf_snvs


def test_parse_vep_response_prefers_mane_canonical():
    mock_payload = [
        {
            "transcript_consequences": [
                {
                    "gene_symbol": "TP53",
                    "transcript_id": "ENST00000413465",
                    "consequence_terms": ["missense_variant"],
                    "swissprot": ["P04637.4"],
                    "protein_start": 43,
                    "amino_acids": "R/H",
                    "canonical": 0,
                },
                {
                    "gene_symbol": "TP53",
                    "transcript_id": "ENST00000269305",
                    "consequence_terms": ["missense_variant"],
                    "swissprot": ["P04637.4"],
                    "protein_start": 175,
                    "amino_acids": "R/H",
                    "canonical": 1,
                    "mane_select": "NM_000546.6",
                },
            ]
        }
    ]

    mapped = parse_vep_response(mock_payload, "chr17", 7675088, "C", "T")
    assert mapped is not None
    assert mapped.gene_symbol == "TP53"
    assert mapped.uniprot_id == "P04637"
    assert mapped.hgvs_p == "R175H"


def test_parse_vcf_snvs(tmp_path):
    vcf_file = tmp_path / "sample.vcf"
    vcf_file.write_text(
        "##fileformat=VCFv4.2\n"
        "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\n"
        "chr17\t7675088\trs28934576\tC\tT,A\t100\tPASS\t.\n"
        "chr17\t7675090\t.\tCG\tC\t100\tPASS\t.\n"
    )
    snvs = parse_vcf_snvs(vcf_file)
    assert snvs == [("17", 7675088, "C", "T"), ("17", 7675088, "C", "A")]

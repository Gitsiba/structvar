"""Genomic VCF coordinate (GRCh38) to canonical UniProt protein residue mapper."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import requests


ENSEMBL_VEP_URL = "https://rest.ensembl.org/vep/human/region"


@dataclass(frozen=True)
class MappedVariant:
    chrom: str
    pos: int
    ref: str
    alt: str
    gene_symbol: str
    uniprot_id: str
    transcript_id: str
    protein_pos: int
    wt_aa: str
    mt_aa: str

    @property
    def hgvs_p(self) -> str:
        return f"{self.wt_aa}{self.protein_pos}{self.mt_aa}"


def parse_vep_response(
    vep_payload: list[dict], chrom: str, pos: int, ref: str, alt: str
) -> MappedVariant | None:
    """Extracts the canonical missense UniProt consequence from an Ensembl VEP JSON payload."""
    if not vep_payload:
        return None

    consequences = vep_payload[0].get("transcript_consequences", [])
    missense_hits = [
        tc
        for tc in consequences
        if "missense_variant" in tc.get("consequence_terms", [])
        and tc.get("swissprot")
        and tc.get("amino_acids")
        and tc.get("protein_start")
    ]
    if not missense_hits:
        return None

    # Prefer MANE Select or Ensembl canonical transcript
    missense_hits.sort(
        key=lambda tc: (bool(tc.get("mane_select")), bool(tc.get("canonical"))),
        reverse=True,
    )
    best = missense_hits[0]
    wt_aa, mt_aa = best["amino_acids"].split("/")

    return MappedVariant(
        chrom=str(chrom).replace("chr", ""),
        pos=int(pos),
        ref=ref.upper(),
        alt=alt.upper(),
        gene_symbol=best.get("gene_symbol", "UNKNOWN"),
        uniprot_id=best["swissprot"][0].split(".")[0],
        transcript_id=best.get("transcript_id", ""),
        protein_pos=int(best["protein_start"]),
        wt_aa=wt_aa,
        mt_aa=mt_aa,
    )


def map_snv_to_uniprot(
    chrom: str, pos: int, ref: str, alt: str, timeout: int = 15
) -> MappedVariant | None:
    """Queries Ensembl VEP REST API (GRCh38) to map a genomic SNV to a UniProt missense change."""
    clean_chrom = str(chrom).replace("chr", "")
    # Ensembl region format: "{chrom}:{start}-{end}:1/{alt}"
    region_str = f"{clean_chrom}:{pos}-{pos}:1/{alt.upper()}"
    headers = {"Content-Type": "application/json", "Accept": "application/json"}
    params = {"uniprot": 1, "canonical": 1, "mane": 1}

    resp = requests.post(
        ENSEMBL_VEP_URL,
        headers=headers,
        params=params,
        json={"variants": [region_str]},
        timeout=timeout,
    )
    resp.raise_for_status()
    return parse_vep_response(resp.json(), clean_chrom, pos, ref, alt)


def parse_vcf_snvs(vcf_path: str | Path) -> list[tuple[str, int, str, str]]:
    """Extracts biallelic/multi-allelic SNV records (chrom, pos, ref, alt) from a plain VCF."""
    records: list[tuple[str, int, str, str]] = []
    with open(vcf_path, "r", encoding="utf-8") as handle:
        for line in handle:
            if line.startswith("#") or not line.strip():
                continue
            parts = line.rstrip("\n").split("\t")
            chrom, pos_str, _, ref, alts = parts[:5]
            for alt in alts.split(","):
                if len(ref) == 1 and len(alt) == 1 and alt != ".":
                    records.append((chrom.replace("chr", ""), int(pos_str), ref, alt))
    return records

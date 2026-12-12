 """# StructVar: Zero-Shot 3D Structural Variant Effect Predictor

[![CI Pipeline](https://github.com/Gitsiba/structvar/actions/workflows/ci.yml/badge.svg)](https://github.com/Gitsiba/structvar/actions/workflows/ci.yml)
![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)
![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)

**StructVar** is a zero-shot computational genomics framework that predicts the pathogenicity of missense Variants of Uncertain Significance (VUS) by fusing **evolutionary sequence constraints** (Meta's **ESM-2** Protein Language Model) with **3D biophysical microenvironment geometry** extracted from **AlphaFold** structures.

---

## Why Fuse Sequence PLMs with 3D Structure?

1. **Sequence-only PLMs suffer from disordered-loop false positives:** Compact protein language models penalize radical amino acid substitutions in intrinsically disordered regions (e.g., *TP53* `P72R`, LLR = -3.31), even when the residue is completely solvent-exposed and structurally tolerant.
2. **Sequence-only PLMs miss buried structural destabilizers:** Conversely, mutations that break internal salt bridges or hydrophobic cores (e.g., *TP53* `R175H` in the zinc-binding loop) can exhibit modest 1D sequence penalties while catastrophically destabilizing the 3D fold.

On a curated 14-variant *TP53* ClinVar benchmark panel (`7` pathogenic hotspots vs. `7` benign polymorphisms), fusing AlphaFold 3D microenvironment features with ESM-2 (`35M`) improves zero-shot classification from **0.347 ROC-AUC (Sequence-Only)** to **0.837 ROC-AUC (StructVar)**:

![TP53 Zero-Shot Benchmark](assets/tp53_benchmark.png)

---

## System Architecture

```text
[Input: GRCh38 VCF SNV or UniProt ID + HGVS Missense Mutation]
       |
       +---> mapping.py: Ensembl VEP REST API (MANE Select / Canonical Isoform)
       |
       +----------------------------------------+
       v                                        v
[sequence_scorer.py]                     [structure_features.py]
 - UniProt FASTA fetcher & cache          - AlphaFold EBI mmCIF fetcher & cache
 - Batched ESM-2 Masked Marginals         - Shrake-Rupley SASA & relative SASA
 - Log-Likelihood Ratio (LLR)             - AlphaFold pLDDT confidence gating
                                          - 10 A C-beta contact packing density
                                          - Side-chain salt bridges (<=4.0 A) & H-bonds (<=3.5 A)
                                          - dVolume, dHydropathy, dFormal Charge
       |                                        |
       +-------------------+--------------------+
                           v
                   [predictor.py]
         Calibrated Logistic Fusion -> [0, 1] Probability
                           |
             +-------------+-------------+
             v                           v
      [Typer + Rich CLI]       [Streamlit + py3Dmol App]

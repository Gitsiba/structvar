"""ESM-2 Protein Language Model Masked Marginal LLR scoring engine."""

from __future__ import annotations

from pathlib import Path
import requests
import torch
import esm


class ESM2SequenceScorer:
    """Computes zero-shot Masked Marginal Log-Likelihood Ratios using Meta's ESM-2."""

    def __init__(
        self,
        model_name: str = "esm2_t33_650M_UR50D",
        cache_dir: str | Path = "./cache",
        device: str | None = None,
    ) -> None:
        self.model_name = model_name
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)

        self.device = torch.device(
            device if device else ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.model, self.alphabet = esm.pretrained.load_model_and_alphabet(model_name)
        self.model = self.model.to(self.device).eval()
        self.batch_converter = self.alphabet.get_batch_converter()

    def fetch_uniprot_sequence(self, uniprot_id: str, timeout: int = 15) -> str:
        """Fetches and caches canonical FASTA sequence from UniProtKB."""
        fasta_cache = self.cache_dir / f"{uniprot_id}.fasta"
        if fasta_cache.exists():
            lines = fasta_cache.read_text(encoding="utf-8").strip().splitlines()
            return "".join(lines[1:])

        url = f"https://rest.uniprot.org/uniprotkb/{uniprot_id}.fasta"
        resp = requests.get(url, timeout=timeout)
        resp.raise_for_status()
        fasta_cache.write_text(resp.text, encoding="utf-8")

        lines = resp.text.strip().splitlines()
        return "".join(lines[1:])

    def score_variants_on_sequence(
        self,
        sequence: str,
        mutations: list[tuple[int, str, str]],
        batch_size: int = 16,
    ) -> list[float]:
        """Computes Masked Marginal LLR for a list of (pos_1idx, wt_aa, mt_aa) tuples."""
        # ESM-2 standard context limit is 1022 residues (+2 special tokens = 1024)
        if len(sequence) > 1022:
            raise ValueError(
                f"Sequence length {len(sequence)} exceeds ESM-2 max context (1022 aa)."
            )

        for pos_1idx, wt_aa, _ in mutations:
            if pos_1idx < 1 or pos_1idx > len(sequence):
                raise IndexError(f"Position {pos_1idx} out of bounds for length {len(sequence)}")
            if sequence[pos_1idx - 1] != wt_aa:
                raise ValueError(
                    f"Wild-type mismatch at {pos_1idx}: expected {wt_aa}, got {sequence[pos_1idx - 1]}"
                )

        llrs: list[float] = []
        for start in range(0, len(mutations), batch_size):
            chunk = mutations[start : start + batch_size]
            batch_data = [(f"var_{i}", sequence) for i in range(len(chunk))]
            _, _, batch_tokens = self.batch_converter(batch_data)
            batch_tokens = batch_tokens.to(self.device)

            # Index 0 is <cls>, so 1-indexed residue position maps directly to token index
            for row_idx, (pos_1idx, _, _) in enumerate(chunk):
                batch_tokens[row_idx, pos_1idx] = self.alphabet.mask_idx

            with torch.no_grad():
                logits = self.model(batch_tokens)["logits"]

            for row_idx, (pos_1idx, wt_aa, mt_aa) in enumerate(chunk):
                log_probs = torch.log_softmax(logits[row_idx, pos_1idx], dim=-1)
                wt_idx = self.alphabet.get_idx(wt_aa)
                mt_idx = self.alphabet.get_idx(mt_aa)
                llrs.append(round(float((log_probs[mt_idx] - log_probs[wt_idx]).item()), 4))

        return llrs

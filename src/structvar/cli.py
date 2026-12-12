"""Command-line interface for structvar."""

from __future__ import annotations

from pathlib import Path
import pandas as pd
from rich.console import Console
from rich.table import Table
import typer

from structvar.predictor import StructVarPredictor

app = typer.Typer(
    name="structvar",
    help="Zero-shot missense variant pathogenicity prediction using ESM-2 + AlphaFold 3D structure.",
    add_completion=False,
)
console = Console()


@app.command("predict")
def predict_single(
    uniprot: str = typer.Option(..., "--uniprot", "-u", help="UniProt accession ID (e.g., P04637)"),
    mutation: str = typer.Option(..., "--mutation", "-m", help="Missense mutation (e.g., R175H)"),
    model: str = typer.Option(
        "esm2_t12_35M_UR50D",
        "--model",
        help="ESM-2 checkpoint (use esm2_t33_650M_UR50D for max accuracy, esm2_t12_35M_UR50D for fast CPU)",
    ),
    cache_dir: Path = typer.Option(Path("./cache"), "--cache-dir", help="Cache directory"),
) -> None:
    """Predict pathogenicity for a single UniProt missense variant."""
    with console.status(f"[bold cyan]Scoring {uniprot} {mutation} with {model}..."):
        predictor = StructVarPredictor(model_name=model, cache_dir=cache_dir)
        res = predictor.predict_protein_variant(uniprot, mutation)

    table = Table(title=f"StructVar Prediction: {res.uniprot_id} ({res.mutation})")
    table.add_column("Metric", style="bold cyan")
    table.add_column("Value", style="white")

    table.add_row("Classification", f"[bold]{res.classification}[/bold]")
    table.add_row("Pathogenicity Probability", f"{res.pathogenicity_prob:.4f}")
    table.add_row("Composite Score", f"{res.composite_score:.4f}")
    table.add_row("ESM-2 Masked LLR", f"{res.esm2_llr:.4f}")
    table.add_row("3D Structural Penalty", f"{res.structural_penalty:.4f}")
    table.add_row("AlphaFold pLDDT", f"{res.features.plddt:.1f}")
    table.add_row("Relative SASA (rSASA)", f"{res.features.rsasa:.3f}")
    table.add_row("10A Contacts / Salt Bridges", f"{res.features.contacts_10a} / {res.features.salt_bridges}")
    table.add_row("Delta Volume / Charge", f"{res.features.delta_volume:+.1f} A^3 / {res.features.delta_charge:+.1f}")

    console.print(table)


@app.command("batch")
def predict_batch(
    input_tsv: Path = typer.Argument(..., help="Input TSV with columns: uniprot_id, hgvs_p"),
    output_tsv: Path = typer.Option(Path("predictions.tsv"), "--out", "-o", help="Output TSV path"),
    model: str = typer.Option("esm2_t12_35M_UR50D", "--model", help="ESM-2 model checkpoint"),
    cache_dir: Path = typer.Option(Path("./cache"), "--cache-dir", help="Cache directory"),
) -> None:
    """Batch-score a TSV file of variants and export results."""
    df = pd.read_csv(input_tsv, sep="\t")
    predictor = StructVarPredictor(model_name=model, cache_dir=cache_dir)

    rows = []
    for _, row in df.iterrows():
        uid = str(row["uniprot_id"])
        mut = str(row["hgvs_p"])
        console.print(f"Scoring [cyan]{uid} {mut}[/cyan]...")
        pred = predictor.predict_protein_variant(uid, mut)
        flat = pred.to_flat_dict()
        if "clinvar_label" in row:
            flat["clinvar_label"] = row["clinvar_label"]
        rows.append(flat)

    out_df = pd.DataFrame(rows)
    out_df.to_csv(output_tsv, sep="\t", index=False)
    console.print(f"[bold green]Saved {len(out_df)} predictions to {output_tsv}[/bold green]")


if __name__ == "__main__":
    app()

"""ROE CLI: ingest / query / stats."""

from __future__ import annotations

import json
import sys

import typer

from .config import ROESettings
from .pipeline import ROEPipeline

app = typer.Typer(add_completion=False, help="ROE - RAGraph Ontological Engine")


@app.command()
def ingest(path: str = typer.Argument(..., help="PDF/MD/TXT Datei zum Ingestieren")):
    """Ingestiert eine Datei: Parsing -> Chunking -> Embeddings -> Graph-Extraktion."""
    pipe = ROEPipeline()
    n = pipe.ingest(path)
    typer.echo(f"Ingestiert: {path} ({n} Chunks, Embeddings + Graph extrahiert)")


@app.command()
def query(question: str = typer.Argument(..., help="Frage an die Engine")):
    """Stellt eine Frage; Antwort + Audit-Metadaten werden ausgegeben."""
    pipe = ROEPipeline()
    result = pipe.query(question)
    typer.echo("=== ANTWORT ===")
    typer.echo(result["answer"])
    audit = result["audit"]
    typer.echo("\n=== AUDIT ===")
    typer.echo(json.dumps({
        "evidence_coverage": audit["evidence_coverage"],
        "reasoning_score": audit["reasoning_score"],
        "recovered": audit["recovered"],
        "rounds": audit["rounds"],
        "n_chunks": len(audit["chunks"]),
        "n_facts": len(audit["facts"]),
        "n_nodes": len(audit["nodes"]),
        "n_edges": len(audit["edges"]),
        "n_paths": len(audit["paths"]),
    }, indent=2))


@app.command()
def stats():
    """Zeigt Speicher-/Graph-Statistiken."""
    pipe = ROEPipeline()
    typer.echo(json.dumps(pipe.stats(), indent=2))


@app.command()
def ask(question: str = typer.Argument(...)):
    """Alias fuer query (nur Antwort, kein Audit)."""
    pipe = ROEPipeline()
    result = pipe.query(question)
    typer.echo(result["answer"])


def main() -> None:
    app()


if __name__ == "__main__":
    main()
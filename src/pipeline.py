"""
CLI Pipeline Runner — end-to-end execution without the UI.

Run:
    python -m src.pipeline --query "Why is revenue dropping?"

Useful for:
- Testing the full pipeline without starting Streamlit
- Batch processing multiple queries
- Debugging intermediate steps
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from loguru import logger
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich import print as rprint

from src.data_loader import load_tables
from src.kpi_engine import build_kpi_table
from src.decision_engine import DecisionEngine
from src.evaluation.evaluator import evaluate_report

console = Console()


def run_pipeline(
    query: str = "Why is revenue dropping?",
    use_rag: bool = True,
    use_llm: bool = True,
    save_report: bool = True,
) -> dict:
    """
    Full pipeline: data → KPIs → anomaly detection → decision → evaluation.
    """
    console.print(Panel.fit("[bold purple]Decision Intelligence Copilot[/bold purple]"))
    console.print(f"[bold]Query:[/bold] {query}\n")

    # Step 1: Load data
    console.print("[cyan]Step 1/5:[/cyan] Loading data…")
    tables = load_tables()

    # Step 2: Compute KPIs
    console.print("[cyan]Step 2/5:[/cyan] Computing KPIs…")
    kpis = build_kpi_table(tables)

    # Step 3: Run decision engine
    console.print("[cyan]Step 3/5:[/cyan] Running decision engine…")
    engine = DecisionEngine(use_rag=use_rag, use_llm=use_llm)
    report = engine.run(kpis=kpis, tables=tables, query=query)

    # Step 4: Evaluate
    console.print("[cyan]Step 4/5:[/cyan] Evaluating report…")
    evaluation = evaluate_report(report.to_dict())

    # Step 5: Display
    console.print("[cyan]Step 5/5:[/cyan] Results:\n")

    # Problem + root cause
    console.print(Panel(
        f"[bold red]Problem:[/bold red] {report.problem}\n\n"
        f"[bold yellow]Root Cause:[/bold yellow] {report.root_cause}\n\n"
        f"[bold green]Confidence:[/bold green] {report.confidence_score:.0%}",
        title="Decision Report",
        border_style="purple",
    ))

    # Actions table
    if report.actions:
        table = Table(title="Recommended Actions", show_header=True, header_style="bold magenta")
        table.add_column("#", width=4)
        table.add_column("Action", width=50)
        table.add_column("Score", width=8)
        table.add_column("Confidence", width=12)

        for i, action in enumerate(report.actions[:5], 1):
            table.add_row(
                str(action.get("rank", i)),
                action.get("action", "")[:50],
                f"{action.get('priority_score', 0):.3f}",
                f"{action.get('confidence', 0):.0%}",
            )
        console.print(table)

    # Evaluation summary
    eval_grade = evaluation.get("overall_grade", "?")
    eval_pct = evaluation.get("grade_pct", 0)
    color = "green" if eval_pct >= 0.75 else "yellow" if eval_pct >= 0.5 else "red"
    console.print(f"\n[{color}]Evaluation Grade: {eval_grade} ({eval_pct:.0%})[/{color}]")

    # Save
    full_output = {
        "query": query,
        "report": report.to_dict(),
        "evaluation": evaluation,
    }

    if save_report:
        output_path = ROOT / "data" / "processed" / "latest_report.json"
        with open(output_path, "w") as f:
            json.dump(full_output, f, indent=2, default=str)
        console.print(f"\n[dim]Report saved to {output_path}[/dim]")

    return full_output


if __name__ == "__main__":
    import typer

    app = typer.Typer()

    @app.command()
    def main(
        query: str = typer.Option("Why is revenue dropping?", "--query", "-q"),
        no_rag: bool = typer.Option(False, "--no-rag"),
        no_llm: bool = typer.Option(False, "--no-llm"),
    ):
        run_pipeline(
            query=query,
            use_rag=not no_rag,
            use_llm=not no_llm,
        )

    app()

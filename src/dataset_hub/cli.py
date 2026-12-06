"""Typer + Rich CLI for launching the Streamlit dashboard, summarizing datasets, and exporting slices."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from typing import Annotated, Literal

import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from dataset_hub import __version__
from dataset_hub.services.analytics import KPIMetrics, summarize_dataset
from dataset_hub.services.datasets import (
    DATASET_SPECS,
    filter_crypto_market,
    filter_exam_statistics,
    filter_fuel_prices,
    load_dataset,
    resolve_dataset_name,
)

app = typer.Typer(
    name="dataset-hub",
    help="India Data Streamlit Hub CLI — launch the dashboard, inspect dataset KPIs, or export data.",
    no_args_is_help=True,
)
console = Console()


def _format_num(value: float | None, precision: int = 2) -> str:
    if value is None:
        return "N/A"
    return f"{value:,.{precision}f}"


@app.command()
def version() -> None:
    """Display the installed dataset-hub version."""
    console.print(f"[bold teal]dataset-hub[/bold teal] v{__version__}")


@app.command()
def run(
    port: Annotated[
        int,
        typer.Option(
            "--port",
            "-p",
            min=1024,
            max=65535,
            help="Port for the Streamlit server.",
        ),
    ] = int(os.getenv("DATASET_HUB_PORT", "8501")),
    host: Annotated[
        str,
        typer.Option(
            "--host",
            "-h",
            help="Network address to bind the Streamlit server.",
        ),
    ] = os.getenv("DATASET_HUB_HOST", "127.0.0.1"),
    headless: Annotated[
        bool,
        typer.Option(
            "--headless",
            help="Run Streamlit in headless mode without opening a browser.",
        ),
    ] = False,
) -> None:
    """Launch the interactive Streamlit dashboard."""
    app_path = Path(__file__).resolve().parent / "app.py"
    if not app_path.exists():
        console.print(f"[red]Dashboard entry point not found: {app_path}[/red]")
        raise typer.Exit(code=1)

    cmd = [
        sys.executable,
        "-m",
        "streamlit",
        "run",
        str(app_path),
        "--server.port",
        str(port),
        "--server.address",
        host,
    ]
    if headless:
        cmd.extend(["--server.headless", "true"])

    console.print(
        Panel.fit(
            f"Starting [bold]India Data Streamlit Hub[/bold] on http://{host}:{port}",
            border_style="teal",
        )
    )
    result = subprocess.run(cmd, shell=False, check=False)
    if result.returncode != 0:
        raise typer.Exit(code=result.returncode)


@app.command()
def summary(
    dataset: Annotated[
        str,
        typer.Argument(
            help="Dataset name or alias: fuel, exams, or crypto.",
        ),
    ],
) -> None:
    """Compute KPIs, coverage bounds, and z-score anomalies for a bundled dataset."""
    try:
        canonical = resolve_dataset_name(dataset)
    except ValueError as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(code=2) from exc

    df = load_dataset(canonical)
    stats = summarize_dataset(canonical, df)
    spec = DATASET_SPECS[canonical]

    console.print(
        Panel(
            f"[bold]{spec.display_name}[/bold] ({spec.filename})\n"
            f"{spec.description}\n\n"
            f"[cyan]Rows:[/cyan] {stats['rows']:,}   "
            f"[cyan]Groups:[/cyan] {stats['entities']}   "
            f"[cyan]Window:[/cyan] {stats['date_min']} -> {stats['date_max']}   "
            f"[cyan]Anomalies (|z|>=2):[/cyan] {stats['anomaly_count']}",
            title="Dataset Overview",
            border_style="cyan",
        )
    )

    kpi_table = Table(
        title="Key Performance Indicators", show_header=True, header_style="bold magenta"
    )
    kpi_table.add_column("Metric", style="bold")
    kpi_table.add_column("Latest", justify="right")
    kpi_table.add_column("Mean", justify="right")
    kpi_table.add_column("Min", justify="right")
    kpi_table.add_column("Max", justify="right")
    kpi_table.add_column("MoM / 1P %", justify="right")
    kpi_table.add_column("YoY / Trailing %", justify="right")
    kpi_table.add_column("Volatility", justify="right")

    for label_key, kpi_key in (
        ("primary_kpi_label", "primary_kpi"),
        ("secondary_kpi_label", "secondary_kpi"),
    ):
        kpi: KPIMetrics = stats[kpi_key]
        kpi_table.add_row(
            str(stats[label_key]),
            _format_num(kpi.latest),
            _format_num(kpi.mean),
            _format_num(kpi.min_val),
            _format_num(kpi.max_val),
            f"{kpi.mom_pct:+.2f}%" if kpi.mom_pct is not None else "N/A",
            f"{kpi.yoy_pct:+.2f}%" if kpi.yoy_pct is not None else "N/A",
            _format_num(kpi.volatility),
        )
    console.print(kpi_table)


@app.command()
def export(
    dataset: Annotated[
        str,
        typer.Argument(
            help="Dataset name or alias: fuel, exams, or crypto.",
        ),
    ],
    out: Annotated[
        Path,
        typer.Option(
            "--out",
            "-o",
            help="Destination file path (.csv or .json).",
        ),
    ],
    fmt: Annotated[
        Literal["csv", "json"],
        typer.Option(
            "--format",
            "-f",
            help="Export file format.",
        ),
    ] = "csv",
    city: Annotated[
        str | None,
        typer.Option("--city", help="Filter fuel dataset by metro city."),
    ] = None,
    symbol: Annotated[
        str | None,
        typer.Option("--symbol", help="Filter crypto dataset by symbol."),
    ] = None,
    year: Annotated[
        int | None,
        typer.Option("--year", help="Filter exams dataset by single year."),
    ] = None,
) -> None:
    """Validate and export a dataset (or filtered slice) to CSV or JSON."""
    try:
        canonical = resolve_dataset_name(dataset)
    except ValueError as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(code=2) from exc

    df = load_dataset(canonical)
    if canonical == "fuel" and city:
        df = filter_fuel_prices(df, cities=[city])
    elif canonical == "crypto" and symbol:
        df = filter_crypto_market(df, symbols=[symbol])
    elif canonical == "exams" and year is not None:
        df = filter_exam_statistics(df, year_range=(year, year))

    if df.empty:
        console.print("[yellow]No rows matched the export filter; nothing written.[/yellow]")
        raise typer.Exit(code=1)

    out.parent.mkdir(parents=True, exist_ok=True)
    if fmt == "json" or out.suffix.lower() == ".json":
        df.to_json(out, orient="records", date_format="iso", indent=2)
    else:
        df.to_csv(out, index=False)

    console.print(
        f"[green]Exported {len(df):,} rows[/green] from [bold]{canonical}[/bold] to [cyan]{out}[/cyan]."
    )


if __name__ == "__main__":
    app()

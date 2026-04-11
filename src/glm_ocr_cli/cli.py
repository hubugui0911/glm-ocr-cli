from enum import Enum
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.progress import BarColumn, Progress, SpinnerColumn, TextColumn
from rich.table import Table

from glm_ocr_cli import __version__
from glm_ocr_cli.pipeline import (
    process as run_pipeline,
    discover_files,
    process_batch,
)
from glm_ocr_cli.service import (
    get_service_status,
    start_service,
    stop_service,
)


class OutputFormat(str, Enum):
    md = "md"
    json = "json"
    all = "all"


app = typer.Typer(
    name="glm-ocr-cli",
    help="GLM-OCR CLI — local OCR pipeline",
    no_args_is_help=True,
    rich_markup_mode="rich",
)
console = Console()


def version_callback(value: bool):
    if value:
        console.print(f"glm-ocr-cli {__version__}")
        raise typer.Exit()


@app.callback(invoke_without_command=True)
def main(
    version: Annotated[
        bool, typer.Option("--version", "-v", help="Show version", is_eager=True)
    ] = False,
):
    version_callback(version)


@app.command()
def process(
    input: Annotated[
        Path,
        typer.Argument(
            help="Input file or directory to process",
            exists=True,
            file_okay=True,
            dir_okay=True,
            readable=True,
            resolve_path=True,
        ),
    ],
    format: Annotated[
        OutputFormat,
        typer.Option(
            "--format",
            "-f",
            case_sensitive=False,
            help="Output format: md, json, or all",
        ),
    ] = OutputFormat.md,
):
    if input.is_file():
        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            transient=True,
            console=console,
        ) as progress:
            task = progress.add_task("Starting OCR service...", total=None)

            def on_progress(stage: str, current: int, total: int) -> None:
                if stage == "service_wait":
                    progress.update(
                        task, description=f"Waiting for service ({current}s)..."
                    )
                    return
                if stage == "layout":
                    progress.update(
                        task,
                        description=f"Layout detection: page {current}/{total}...",
                    )
                    return
                if stage == "recognition":
                    progress.update(
                        task,
                        description=f"VLM recognition: {current}/{total} regions...",
                    )
                    return
                progress.update(task, description="Processing OCR...")

            progress.update(task, description="Processing OCR...")
            result = run_pipeline(
                input_path=input,
                fmt=format.value,
                progress_callback=on_progress,
            )

        elapsed = result["elapsed"]
        files = result["files"]
        failures = result.get("failures", [])

        console.print(f"\n[bold green]Done![/bold green] ({elapsed:.1f}s)")
        console.print(f"Input:  {result['input']}")
        for f in files:
            console.print(f"Output: {f}")

        if failures:
            console.print(f"\n⚠ {len(failures)} regions failed:", style="yellow")
            for failure in failures:
                page = failure.get("page", "?")
                region_index = failure.get("region_index", "?")
                task_type = failure.get("task_type", "text")
                console.print(
                    f"  Page {page}, region {region_index} ({task_type})",
                    style="yellow",
                )
            raise typer.Exit(1)

    else:
        files = discover_files(input)
        if not files:
            console.print(f"[red]Error:[/red] No supported files found in {input}")
            raise typer.Exit(1)

        console.print(f"Found {len(files)} file(s) to process")

        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            transient=True,
            console=console,
        ) as progress:
            overall_task = progress.add_task(
                f"[bold cyan]Processing files (0/{len(files)})",
                total=len(files),
            )
            inner_task = None
            current_file: list[Path | None] = [None]

            def on_batch_progress(
                stage: str, current: int, total: int, filename: str = ""
            ) -> None:
                nonlocal inner_task
                if stage == "batch_file":
                    progress.update(
                        overall_task,
                        description=f"[bold cyan]Processing files ({current}/{total})",
                        completed=current,
                    )
                    if inner_task is not None:
                        progress.remove_task(inner_task)
                        inner_task = None
                    if filename:
                        current_file[0] = Path(filename)
                elif stage == "service_wait":
                    if inner_task is None:
                        inner_task = progress.add_task(
                            "[green]Waiting for service...", total=None
                        )
                    progress.update(
                        inner_task,
                        description=f"[green]Waiting for service ({current}s)...",
                    )
                elif stage == "layout":
                    fname = current_file[0].name if current_file[0] else ""
                    if inner_task is None:
                        inner_task = progress.add_task(
                            f"[green]{fname} — Layout detection...", total=total
                        )
                    progress.update(
                        inner_task,
                        description=f"[green]{fname} — Layout: {current}/{total} pages",
                        completed=current,
                        total=total,
                    )
                elif stage == "recognition":
                    fname = current_file[0].name if current_file[0] else ""
                    if inner_task is None:
                        inner_task = progress.add_task(
                            f"[green]{fname} — VLM recognition...", total=total
                        )
                    progress.update(
                        inner_task,
                        description=f"[green]{fname} — Recognition: {current}/{total} regions",
                        completed=current,
                        total=total,
                    )

            result = process_batch(
                files,
                fmt=format.value,
                progress_callback=on_batch_progress,
            )

        console.print(
            f"\n[bold green]Batch complete![/bold green] "
            f"({result['elapsed']:.1f}s) — "
            f"{result['succeeded']} succeeded, {result['failed']} failed"
        )
        for f in result.get("files", []):
            console.print(f"  Output: {f}")

        if result.get("failures"):
            console.print(f"\n[yellow]Failed files:[/yellow]")
            for failure in result["failures"]:
                console.print(
                    f"  [yellow]{failure['file']}[/yellow]: {failure['error']}"
                )
            raise typer.Exit(1)


service_app = typer.Typer(help="Manage the OCR service")
app.add_typer(service_app, name="service")


@service_app.command()
def status():
    info = get_service_status()

    table = Table(title="GLM-OCR Service Status")
    table.add_column("Property", style="bold")
    table.add_column("Value")

    table.add_row("Service", info["service"])
    table.add_row("Active", "[green]yes[/green]" if info["active"] else "[red]no[/red]")
    table.add_row(
        "Healthy", "[green]yes[/green]" if info["healthy"] else "[red]no[/red]"
    )

    console.print(table)


@service_app.command()
def start():
    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        transient=True,
        console=console,
    ) as progress:
        progress.add_task("Starting service and waiting for readiness...", total=None)
        success = start_service()

    if success:
        console.print("[bold green]Service started and healthy.[/bold green]")
    else:
        console.print(
            "[bold red]Service failed to become healthy within timeout.[/bold red]"
        )
        raise typer.Exit(1)


@service_app.command()
def stop():
    stop_service()
    console.print("[bold green]Service stopped.[/bold green]")

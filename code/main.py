"""
APEX Main — CLI Entry Point.

Usage:
    python code/main.py
    python code/main.py --skip-calibration
    python code/main.py --verbose
    python code/main.py --input path/to/tickets.csv --output path/to/output.csv
"""

import argparse
import csv
import sys
import os
import time
from pathlib import Path

# Ensure code/ is on the path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from dotenv import load_dotenv
load_dotenv()  # Load .env file

from rich.console import Console
from rich.live import Live
from rich.table import Table
from rich.panel import Panel

from config import DATA_DIR, SUPPORT_TICKETS_DIR
from agent import APEXAgent
from logger import log_session_start, log_ticket_processed, log_calibration_result
from ui.display import print_banner, print_ticket_result, print_summary_table

console = Console()


def parse_args():
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(
        description="APEX Support Triage Agent — Adaptive Pipeline for EXpert triage"
    )
    parser.add_argument(
        "--input", type=str,
        default=str(SUPPORT_TICKETS_DIR / "support_tickets.csv"),
        help="Path to input support_tickets.csv"
    )
    parser.add_argument(
        "--output", type=str,
        default=str(SUPPORT_TICKETS_DIR / "output.csv"),
        help="Path to output.csv"
    )
    parser.add_argument(
        "--verbose", action="store_true",
        help="Show per-stage details for each ticket"
    )
    parser.add_argument(
        "--skip-calibration", action="store_true",
        help="Skip startup self-eval against sample tickets"
    )
    return parser.parse_args()


def main():
    """Main entry point."""
    args = parse_args()
    repo_root = str(Path(__file__).resolve().parent.parent)

    # ── 1. Banner ──────────────────────────────────────────────
    print_banner()

    # ── 2. Log session start ───────────────────────────────────
    log_session_start(repo_root)

    # ── 3. Load corpus ─────────────────────────────────────────
    with console.status("[bold cyan]Loading corpus...", spinner="dots"):
        agent = APEXAgent(
            data_dir=DATA_DIR,
            sample_csv=SUPPORT_TICKETS_DIR / "sample_support_tickets.csv"
        )

    console.print(
        f"[green]✓[/green] Loaded [bold]{774}[/bold] docs → "
        f"[bold]{agent.chunk_count}[/bold] chunks across "
        f"[bold]{len(agent.domain_counts)}[/bold] domains"
    )
    for domain, count in sorted(agent.domain_counts.items()):
        console.print(f"  [dim]• {domain}: {count} chunks[/dim]")
    console.print()

    # ── 4. Calibration ─────────────────────────────────────────
    if not args.skip_calibration:
        console.print("[bold cyan]Running startup calibration against 10 sample tickets...[/bold cyan]")
        sample_csv = SUPPORT_TICKETS_DIR / "sample_support_tickets.csv"
        cal_stats = agent.calibrator.calibrate(agent, sample_csv)
        log_calibration_result(cal_stats, repo_root)
        console.print()
    else:
        console.print("[dim]Calibration skipped (--skip-calibration)[/dim]\n")

    # ── 5. Read input CSV ──────────────────────────────────────
    input_path = Path(args.input)
    if not input_path.exists():
        console.print(f"[red]Error: Input file not found: {input_path}[/red]")
        sys.exit(1)

    tickets = []
    with open(input_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            tickets.append(row)

    console.print(f"[green]✓[/green] Loaded [bold]{len(tickets)}[/bold] tickets from {input_path.name}\n")

    # ── 6. Process tickets ─────────────────────────────────────
    results = []

    table = Table(show_header=True, header_style="bold magenta", expand=True)
    table.add_column("Ticket ID", justify="right", style="cyan", no_wrap=True)
    table.add_column("Assigned Router", style="green")
    table.add_column("Retrieval Strategy", style="yellow")
    table.add_column("Latency (ms)", justify="right", style="magenta")
    table.add_column("Status", style="bold white")

    with Live(table, console=console, refresh_per_second=4) as live:
        for i, ticket in enumerate(tickets):
            issue = ticket.get("Issue", "")
            subject = ticket.get("Subject", "")
            company = ticket.get("Company", "")

            try:
                result = agent.process(issue, subject, company)
            except Exception as e:
                console.print(f"[red]Error on ticket {i+1}: {e}[/red]")
                result = {
                    "issue": issue,
                    "subject": subject,
                    "company": company,
                    "response": "An error occurred processing this ticket. It has been escalated.",
                    "product_area": "general_support",
                    "status": "escalated",
                    "request_type": "product_issue",
                    "justification": f"Processing error: {str(e)[:100]}",
                    "confidence": 0.0,
                    "cache_hit": False,
                    "router": "Error",
                    "retrieval": "Error",
                    "latency_ms": 0.0,
                }

            results.append(result)

            status_color = "red" if result.get("status") == "escalated" else "green"
            table.add_row(
                str(i + 1),
                result.get("router", "Unknown"),
                result.get("retrieval", "Unknown"),
                str(result.get("latency_ms", 0.0)),
                f"[{status_color}]{result.get('status', 'unknown').upper()}[/{status_color}]"
            )

            # Log to AGENTS.md-compliant log
            log_ticket_processed(
                ticket_num=i + 1,
                issue=issue,
                status=result.get("status", "unknown"),
                product_area=result.get("product_area", ""),
                confidence=result.get("confidence", 0),
                repo_root=repo_root,
            )

    # ── 7. Write output CSV ────────────────────────────────────
    output_path = Path(args.output)
    output_fields = [
        "issue", "subject", "company", "response",
        "product_area", "status", "request_type", "justification",
        "cache_hit", "router", "retrieval", "latency_ms"
    ]

    with open(output_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=output_fields)
        writer.writeheader()
        for result in results:
            row = {k: result.get(k, "") for k in output_fields}
            writer.writerow(row)

    console.print(f"\n[green]✓[/green] Output written to [bold]{output_path}[/bold]")

    # ── 8. Print summary table ─────────────────────────────────
    print_summary_table(results)

    # ── 9. Cache stats ─────────────────────────────────────────
    cache_stats = agent.cache.stats
    console.print(
        f"\n[dim]Cache: {cache_stats['hits']} hits, "
        f"{cache_stats['misses']} misses[/dim]"
    )

    console.print(f"\n[bold green]✓ Done! {len(results)} tickets processed.[/bold green]")


if __name__ == "__main__":
    main()

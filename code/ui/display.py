"""
APEX UI — Rich terminal display components.

Banner, ticket panels, progress bars, summary tables.
"""

from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.text import Text
from rich import box

console = Console()


def print_banner():
    """Print the APEX startup banner."""
    banner = Text()
    banner.append("+----------------------------------------+\n", style="bold cyan")
    banner.append("|  ", style="bold cyan")
    banner.append("APEX Support Triage Agent", style="bold white")
    banner.append("           |\n", style="bold cyan")
    banner.append("|  ", style="bold cyan")
    banner.append("Adaptive Pipeline for EXpert", style="dim white")
    banner.append("        |\n", style="bold cyan")
    banner.append("|  ", style="bold cyan")
    banner.append("triage - HackerRank Orchestrate", style="dim white")
    banner.append("     |\n", style="bold cyan")
    banner.append("+----------------------------------------+", style="bold cyan")
    console.print(banner)
    console.print()


def print_ticket_result(index: int, total: int, result: dict, verbose: bool = False):
    """Print a Rich panel for each processed ticket."""
    status = result.get("status", "unknown").upper()
    company = result.get("company", "unknown")
    domain = result.get("product_area", "")
    request_type = result.get("request_type", "")
    confidence = result.get("confidence", 0)

    # Status color
    status_color = "green" if status == "REPLIED" else "yellow"

    # Domain badge
    domain_badges = {
        "hackerrank": "[blue]HR[/blue]",
        "claude": "[magenta]CL[/magenta]",
        "visa": "[yellow]VI[/yellow]",
    }
    badge = domain_badges.get(company.lower() if company else "", "[dim]??[/dim]")

    # Build body
    body_parts = [
        f"{badge}  [bold]{domain}[/bold]  |  {request_type}  |  "
        f"confidence: [bold]{confidence:.0%}[/bold]" if isinstance(confidence, float)
        else f"{badge}  [bold]{domain}[/bold]  |  {request_type}"
    ]

    if verbose:
        issue = result.get("issue", "")[:100]
        response = result.get("response", "")[:200]
        justification = result.get("justification", "")[:150]
        body_parts.append(f"\n[dim]Issue:[/dim] {issue}")
        body_parts.append(f"[dim]Response:[/dim] {response}")
        body_parts.append(f"[dim]Justification:[/dim] {justification}")

    body = "\n".join(body_parts)

    console.print(Panel(
        body,
        title=f"[bold]Ticket {index}/{total} · {company} · [{status_color}]{status}[/{status_color}][/bold]",
        border_style=status_color,
        padding=(0, 1),
        box=box.ASCII,
    ))


def print_summary_table(results: list[dict]):
    """Print final summary table grouped by domain."""
    # Count by domain
    domain_stats = {}
    for r in results:
        company = (r.get("company") or "unknown").lower()
        # Normalize company to domain
        if "hackerrank" in company:
            domain = "HackerRank"
        elif "claude" in company:
            domain = "Claude"
        elif "visa" in company:
            domain = "Visa"
        else:
            domain = "Other"

        if domain not in domain_stats:
            domain_stats[domain] = {"count": 0, "replied": 0, "escalated": 0}

        domain_stats[domain]["count"] += 1
        status = r.get("status", "").lower()
        if status == "replied":
            domain_stats[domain]["replied"] += 1
        elif status == "escalated":
            domain_stats[domain]["escalated"] += 1

    # Build table
    table = Table(
        title="[bold]Processing Summary[/bold]",
        box=box.ASCII,
        show_lines=True,
    )
    table.add_column("Domain", style="bold cyan", min_width=12)
    table.add_column("Count", justify="center", style="bold")
    table.add_column("Replied / Escalated", justify="center")

    total_replied = 0
    total_escalated = 0

    for domain in sorted(domain_stats.keys()):
        stats = domain_stats[domain]
        table.add_row(
            domain,
            str(stats["count"]),
            f"[green]{stats['replied']}[/green] / [yellow]{stats['escalated']}[/yellow]"
        )
        total_replied += stats["replied"]
        total_escalated += stats["escalated"]

    table.add_row(
        "[bold]Total[/bold]",
        f"[bold]{len(results)}[/bold]",
        f"[bold green]{total_replied}[/bold green] / [bold yellow]{total_escalated}[/bold yellow]",
    )

    console.print()
    console.print(table)

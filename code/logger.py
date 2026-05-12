"""
APEX Logger — AGENTS.md compliant log.txt writer.

Appends session start and per-ticket entries to ~/hackerrank_orchestrate/log.txt
"""

import os
from datetime import datetime, timezone, timedelta
from pathlib import Path


def _get_log_path() -> Path:
    """Get platform-appropriate log file path."""
    home = Path.home()
    log_dir = home / "hackerrank_orchestrate"
    log_dir.mkdir(parents=True, exist_ok=True)
    return log_dir / "log.txt"


def _timestamp() -> str:
    """ISO-8601 timestamp with timezone."""
    return datetime.now().astimezone().isoformat()


def _time_remaining() -> str:
    """Compute time remaining until 2026-05-02T11:00:00+05:30."""
    ist = timezone(timedelta(hours=5, minutes=30))
    deadline = datetime(2026, 5, 2, 11, 0, 0, tzinfo=ist)
    now = datetime.now(ist)
    delta = deadline - now

    if delta.total_seconds() <= 0:
        return "0d 0h 0m (deadline passed)"

    days = delta.days
    hours, rem = divmod(delta.seconds, 3600)
    minutes = rem // 60
    return f"{days}d {hours}h {minutes}m"


def _get_branch() -> str:
    """Get current git branch."""
    try:
        import subprocess
        result = subprocess.run(
            ["git", "rev-parse", "--abbrev-ref", "HEAD"],
            capture_output=True, text=True, timeout=5
        )
        return result.stdout.strip() or "unknown"
    except Exception:
        return "unknown"


def log_session_start(repo_root: str) -> None:
    """Append §5.1 session start entry to log."""
    log_path = _get_log_path()
    ts = _timestamp()
    branch = _get_branch()
    remaining = _time_remaining()

    entry = (
        f"\n## {ts} SESSION START\n\n"
        f"Agent: APEX (Antigravity)\n"
        f"Repo Root: {repo_root}\n"
        f"Branch: {branch}\n"
        f"Worktree: main\n"
        f"Parent Agent: none\n"
        f"Language: py\n"
        f"Time Remaining: {remaining}\n"
    )

    with open(log_path, "a", encoding="utf-8", newline="\n") as f:
        f.write(entry)


def log_ticket_processed(ticket_num: int, issue: str, status: str,
                          product_area: str, confidence: float,
                          repo_root: str) -> None:
    """Append §5.2 per-turn entry for a processed ticket."""
    log_path = _get_log_path()
    ts = _timestamp()
    branch = _get_branch()

    # Truncate issue for logging (no PII beyond what's in the ticket)
    issue_log = issue[:200].replace("\n", " ").strip()

    entry = (
        f"\n## {ts} Processed ticket {ticket_num}: {status}\n\n"
        f"User Prompt (verbatim, secrets redacted):\n"
        f"{issue_log}\n\n"
        f"Agent Response Summary:\n"
        f"Status: {status}, Product Area: {product_area}, "
        f"Confidence: {confidence:.0%}. "
        f"Ticket processed through APEX 7-stage pipeline.\n\n"
        f"Actions:\n"
        f"* Processed ticket {ticket_num}\n"
        f"* Wrote result to output.csv\n\n"
        f"Context:\n"
        f"tool=APEX\n"
        f"branch={branch}\n"
        f"repo_root={repo_root}\n"
        f"worktree=main\n"
        f"parent_agent=none\n"
    )

    with open(log_path, "a", encoding="utf-8", newline="\n") as f:
        f.write(entry)


def log_calibration_result(stats: dict, repo_root: str) -> None:
    """Log calibration results."""
    log_path = _get_log_path()
    ts = _timestamp()

    entry = (
        f"\n## {ts} Calibration complete\n\n"
        f"User Prompt (verbatim, secrets redacted):\n"
        f"[Automated calibration against 10 sample tickets]\n\n"
        f"Agent Response Summary:\n"
        f"Status accuracy: {stats.get('status_accuracy', 0)}/10 "
        f"({stats.get('status_pct', 0)}%), "
        f"Type accuracy: {stats.get('type_accuracy', 0)}/10 "
        f"({stats.get('type_pct', 0)}%). "
        f"Threshold adjusted: {stats.get('threshold_adjusted', False)}.\n\n"
        f"Actions:\n"
        f"* Ran calibration on 10 sample tickets\n"
        f"* Adjusted escalation threshold if needed\n\n"
        f"Context:\n"
        f"tool=APEX\n"
        f"repo_root={repo_root}\n"
        f"worktree=main\n"
        f"parent_agent=none\n"
    )

    with open(log_path, "a", encoding="utf-8", newline="\n") as f:
        f.write(entry)

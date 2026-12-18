from pathlib import Path


def human_bytes(value: int) -> str:
    """Format byte counts for readable upload limits."""
    for unit in ("B", "KB", "MB", "GB"):
        if value < 1024:
            return f"{value:.1f} {unit}"
        value /= 1024
    return f"{value:.1f} TB"

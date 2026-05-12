"""
APEX Corpus Loader — load all .md files, chunk by ## headings, return rich doc objects.
"""

import re
import yaml
from pathlib import Path


def _parse_frontmatter(content: str) -> tuple[dict, str]:
    """Extract YAML frontmatter and return (metadata, body)."""
    if content.startswith("---"):
        parts = content.split("---", 2)
        if len(parts) >= 3:
            try:
                meta = yaml.safe_load(parts[1]) or {}
                body = parts[2].strip()
                return meta, body
            except yaml.YAMLError:
                pass
    return {}, content


def _truncate_at_sentence(text: str, max_len: int = 2000) -> str:
    """Truncate text at the nearest sentence boundary before max_len."""
    if len(text) <= max_len:
        return text
    truncated = text[:max_len]
    # Find last sentence boundary
    for sep in [". ", ".\n", "!\n", "?\n", "! ", "? "]:
        idx = truncated.rfind(sep)
        if idx > max_len // 2:
            return truncated[:idx + 1].strip()
    return truncated.strip()


def _infer_domain(file_path: Path, data_dir: Path) -> str:
    """Infer domain from path segment after data/."""
    try:
        rel = file_path.relative_to(data_dir)
        parts = rel.parts
        if parts:
            domain = parts[0].lower()
            if domain in ("hackerrank", "claude", "visa"):
                return domain
    except ValueError:
        pass
    return "unknown"


def _infer_product_area(file_path: Path, data_dir: Path, domain: str) -> str:
    """Infer product_area from the next path segment after domain."""
    try:
        rel = file_path.relative_to(data_dir)
        parts = rel.parts
        if len(parts) >= 2:
            return parts[1].lower().replace("-", "_")
    except ValueError:
        pass
    return domain


def _chunk_by_headings(body: str) -> list[tuple[str, str]]:
    """
    Split body text by ## headings.
    Returns list of (heading_title, chunk_text) tuples.
    Content before the first ## heading gets heading "overview".
    """
    chunks = []
    # Split on ## headings (not ### or #)
    pattern = r"^##\s+(.+)$"
    lines = body.split("\n")

    current_heading = "overview"
    current_lines = []

    for line in lines:
        match = re.match(pattern, line)
        if match:
            # Save previous chunk
            text = "\n".join(current_lines).strip()
            if text:
                chunks.append((current_heading, text))
            current_heading = match.group(1).strip()
            current_lines = []
        else:
            current_lines.append(line)

    # Save last chunk
    text = "\n".join(current_lines).strip()
    if text:
        chunks.append((current_heading, text))

    return chunks


def load_corpus(data_dir: Path) -> list[dict]:
    """
    Walk data_dir recursively. For each .md file:
    1. Parse YAML frontmatter
    2. Extract title, source_url, description, last_modified
    3. Infer domain and product_area from path
    4. Chunk by ## headings
    5. Skip chunks with fewer than 50 characters
    6. Cap chunk_text at 2000 characters

    Returns flat list of chunk dicts.
    """
    data_dir = Path(data_dir)
    all_chunks = []

    for md_path in sorted(data_dir.rglob("*.md")):
        try:
            content = md_path.read_text(encoding="utf-8", errors="replace")
        except Exception:
            continue

        meta, body = _parse_frontmatter(content)

        # Extract metadata
        title = meta.get("title", "") or md_path.stem.replace("-", " ").title()
        source_url = meta.get("source_url", "")
        description = meta.get("description", "")
        last_modified = meta.get("last_updated_exact", "")

        # Infer domain and product area
        domain = _infer_domain(md_path, data_dir)
        product_area = _infer_product_area(md_path, data_dir, domain)

        # Chunk by ## headings
        heading_chunks = _chunk_by_headings(body)

        # If no headings found, treat entire body as one chunk
        if not heading_chunks and body.strip():
            heading_chunks = [("overview", body.strip())]

        for chunk_idx, (chunk_title, chunk_text) in enumerate(heading_chunks):
            # Skip tiny chunks
            if len(chunk_text) < 50:
                continue

            # Truncate long chunks at sentence boundary
            chunk_text = _truncate_at_sentence(chunk_text, 2000)

            # Build index text: title + chunk_title + description + chunk_text
            index_parts = [title, chunk_title]
            if description:
                index_parts.append(description)
            index_parts.append(chunk_text)
            index_text = " ".join(index_parts)

            chunk_dict = {
                "id": f"{md_path.stem}_{chunk_idx}",
                "file_path": str(md_path),
                "domain": domain,
                "product_area": product_area,
                "title": title,
                "chunk_title": chunk_title,
                "chunk_text": chunk_text,
                "index_text": index_text,
                "source_url": source_url,
            }
            all_chunks.append(chunk_dict)

    return all_chunks

"""
parser.py — Resume PDF → structured JSON

Strategy for handling variable resume structure:
  • Section headers  : ALL-CAPS lines are detected via regex, then fuzzy-matched
                       (token overlap + sequence ratio) against known alias lists.
  • Skill categories : Same fuzzy matching maps arbitrary labels ("Frameworks",
                       "Software", "Tools & Tech") to canonical keys.
  • No external NLP / LLM calls — only stdlib (re, difflib, json) + pymupdf stack.
"""

import re
import json
import difflib
from pathlib import Path

import pymupdf
import pymupdf4llm


# ── Canonical section aliases ──────────────────────────────────────────────────
#   Add more aliases here as you encounter new resume formats.

SECTION_ALIASES: dict[str, list[str]] = {
    "skill_set": [
        "skill set", "skills", "technical skills", "competencies",
        "technical competencies", "core competencies", "technologies",
        "technical expertise",
    ],
    "areas_of_interest": [
        "areas of interest", "area of interest", "interests",
        "domains of interest", "research interests", "fields of interest",
        "career interests",
    ],
    "academic_record": [
        "academic record", "academic qualification", "education",
        "qualification", "academic background", "educational qualification",
        "academics", "academic details", "educational details",
    ],
    "projects": [
        "projects", "project", "academic projects", "non academic projects",
        "non-academic projects", "experience", "work experience",
        "internship", "internships", "project work", "project details",
    ],
    "extra_curricular": [
        "extra curricular activities and achievements",
        "extracurricular activities", "extra curricular",
        "co curricular", "activities and achievements", "achievements",
        "extra curricular activities", "extracurricular",
        "co-curricular activities", "positions of responsibility",
        "activities", "awards and achievements",
    ],
}

# ── Canonical skill category aliases ──────────────────────────────────────────

SKILL_CATEGORY_ALIASES: dict[str, list[str]] = {
    "languages": [
        "language", "languages", "programming languages",
        "coding languages", "programming",
    ],
    "tools": [
        "tool", "tools", "technologies", "frameworks", "software",
        "skills", "libraries", "frameworks and tools", "tools and technologies",
        "softwares", "software tools", "tech stack",
    ],
    "platforms": [
        "platform", "platforms", "os", "operating systems",
        "environment", "operating system", "environments",
    ],
    "databases": [
        "database", "databases", "db", "data stores", "dbms",
    ],
}


# ── Fuzzy matcher ──────────────────────────────────────────────────────────────

def best_match(
    query: str,
    aliases_map: dict[str, list[str]],
    threshold: float = 0.50,
) -> str | None:
    """
    Match `query` against alias lists using two complementary scores:
      1. Token-overlap  : fraction of alias words present in the query tokens.
                          Great for long headers like "NON - ACADEMIC PROJECTS".
      2. Sequence ratio : difflib character-level similarity.
                          Great for short / slightly misspelled strings.
    Returns the canonical key with the highest score, or None if below threshold.
    """
    query_tokens = set(re.findall(r"[a-z]+", query.lower()))
    query_norm = re.sub(r"[-–]", " ", query.lower())

    best_key, best_score = None, 0.0

    for canonical, aliases in aliases_map.items():
        for alias in aliases:
            alias_tokens = set(re.findall(r"[a-z]+", alias.lower()))

            # Token-overlap: what fraction of alias words appear in the query
            coverage = (
                len(query_tokens & alias_tokens) / len(alias_tokens)
                if alias_tokens
                else 0.0
            )

            # Sequence ratio on normalised strings
            seq = difflib.SequenceMatcher(None, query_norm, alias).ratio()

            score = max(coverage, seq)
            if score > best_score:
                best_score = score
                best_key = canonical

    return best_key if best_score >= threshold else None


# ── Markdown cleaner ─────────────────────────────────────────────────────────

_MD_BOLD_ITALIC = re.compile(r"[_*]{1,3}([^_*\n]+?)[_*]{1,3}")
_MD_CODE        = re.compile(r"`+([^`]*)`+")


def strip_markdown(text: str) -> str:
    """Remove bold/italic/code markdown markers from text, preserving content."""
    text = _MD_BOLD_ITALIC.sub(r"\1", text)
    text = _MD_CODE.sub(r"\1", text)
    return text


# ── Section splitter ───────────────────────────────────────────────────────────

def split_into_sections(text: str) -> dict[str, str]:
    """
    Detect section headers and split the resume text into named blocks.

    Handles two common formats produced by pymupdf4llm:
      1. Plain ALL-CAPS lines  : "SKILL SET"
      2. Markdown bold headers : "## **SKILL SET**" or "**SKILL SET**"

    Returns {raw_header: section_content}.
    """
    # Normalise markdown bold/heading markers so both formats share one regex
    cleaned = re.sub(r"#{1,6}\s*\*{1,2}([^*\n]+)\*{1,2}", r"\1", text)
    # Also strip inline bold around all-caps words
    cleaned = re.sub(r"\*{1,2}([A-Z][A-Z\s\-&/]{2,}[A-Z])\*{1,2}", r"\1", cleaned)

    header_re = re.compile(
        r"^([A-Z][A-Z\s\-&/]{2,}[A-Z])\s*$", re.MULTILINE
    )
    matches = list(header_re.finditer(cleaned))
    sections: dict[str, str] = {}
    for i, m in enumerate(matches):
        header = m.group(1).strip()
        start = m.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(cleaned)
        sections[header] = cleaned[start:end].strip()
    return sections


# ── Individual field extractors ────────────────────────────────────────────────

def extract_roll_number(text: str) -> str | None:
    """
    Scan the first ~400 characters (resume header region) for a roll-number token.
    Pattern: 4–10 character alphanumeric string that contains BOTH digits and
    uppercase letters (e.g. 23PT28, 21CS001, B220234CS).
    Common technical acronyms are skipped as false positives.
    """
    FALSE_POSITIVES = {
        "CGPA", "GPA", "SQL", "API", "LMS", "CSS", "HTML",
        "PDF", "URL", "CBSE", "AISSCE", "AISSE", "ISBN",
    }
    header = text[:400]
    candidates = re.findall(
        r"\b(?=[A-Z0-9]*[0-9])(?=[A-Z0-9]*[A-Z])[A-Z0-9]{4,10}\b",
        header,
    )
    for c in candidates:
        if c not in FALSE_POSITIVES:
            return c
    return None


def parse_skill_table(section_text: str) -> dict[str, list[str]]:
    """
    Parse a skill table from section text.

    Handles two formats:
      • Markdown : |Languages|Python, C++, C|
      • ASCII    : | Languages | Python, C++, C | (with spaces & border rows)

    Category labels are fuzzy-matched to canonical keys so arbitrary names
    like "Frameworks", "Software", "Tech Stack" still resolve correctly.
    """
    result: dict[str, list[str]] = {}

    for line in section_text.splitlines():
        line = line.strip()
        if not line.startswith("|"):
            continue
        # Strip leading/trailing pipes, split on remaining pipes
        parts = [p.strip() for p in line.strip("|").split("|")]
        if len(parts) < 2:
            continue
        raw_cat, skills_str = parts[0], parts[1]
        # Skip separator rows like |---|---|
        if re.fullmatch(r"[\-\+:]+", raw_cat):
            continue
        if not raw_cat or not skills_str:
            continue
        canonical_cat = best_match(raw_cat, SKILL_CATEGORY_ALIASES) or raw_cat.lower()
        skills = [s.strip() for s in re.split(r"[,،、]", skills_str) if s.strip()]
        result.setdefault(canonical_cat, []).extend(skills)
    return result


def parse_bullet_list(section_text: str) -> list[str]:
    """
    Extract bullet items as a clean list.
    Handles:
      - ● / • style bullets
      - Markdown list items starting with '- ' at the beginning of a line
    Strips markdown bold/italic markers from the output.
    """
    clean = strip_markdown(section_text)
    # Try ●/• first; if none found fall back to markdown '-' list items
    if re.search(r"[●•]", clean):
        items = re.split(r"[●•]", clean)
    else:
        # Match lines beginning with '- ' (markdown list)
        items = re.split(r"(?m)^[-*]\s+", clean)
    return [item.strip() for item in items if item.strip()]


def extract_cgpa(section_text: str) -> float | None:
    """Return the first CGPA value found in `section_text`."""
    m = re.search(r"(\d+\.\d+)\s*CGPA", section_text, re.IGNORECASE)
    return float(m.group(1)) if m else None


def extract_project_bullets(section_text: str, proj_type: str) -> list[dict]:
    """
    Extract project entries from a section's bullet points.

    Handles both bullet styles that pymupdf4llm may produce:
      - Markdown '- **Title:** description' lines
      - ● symbol bullets

    A section can contain a mix (e.g. ACADEMIC RECORD has ● grade rows AND
    '- **Title:**' project rows), so we always try BOTH split strategies and
    deduplicate by title. The project-entry heuristic acts as the filter:
        <title (≤ 80 chars)>: <substantial description (≥ 60 chars)>

    Returns list of {title, description, type}.
    """
    clean = strip_markdown(section_text)
    seen_titles: set[str] = set()
    projects = []

    def _process_bullets(bullets: list[str], strip_fn) -> None:
        for raw in bullets:
            bullet = strip_fn(raw)
            if not bullet:
                continue
            m = re.match(r"^(.{3,80}?):\s*(.{60,})", bullet, re.DOTALL)
            if not m:
                continue
            title = m.group(1).strip().rstrip("*_ ").lstrip("-* ").strip()
            # If the title itself starts with '-', it's an undivided blob — skip
            if not title or title.startswith("-"):
                continue
            if title in seen_titles:
                continue
            seen_titles.add(title)
            projects.append({"title": title, "description": bullet.strip(), "type": proj_type})

    # Strategy 1: markdown '- ' list items (handles academic internship projects)
    md_bullets = re.split(r"(?m)^[-*]\s+", clean)
    _process_bullets(md_bullets, lambda b: b.strip())

    # Strategy 2: ● symbol bullets (handles ●-delimited project lists)
    circle_bullets = re.split(r"(?=●)", clean)
    _process_bullets(circle_bullets, lambda b: b.strip().lstrip("●").strip())

    return projects


# ── Main parser ────────────────────────────────────────────────────────────────

def parse_resume(pdf_path: str, output_path: str | None = None) -> dict:
    """
    Parse a resume PDF and return a structured dict with the following keys:
        roll_number      : str  | None
        cgpa             : float | None
        skill_set        : dict  {canonical_category: [skills]}
        areas_of_interest: list[str]
        projects         : list[{title, description, type}]
        extra_curricular : list[str]

    Args:
        pdf_path    : Path to the input PDF.
        output_path : Optional path to write the JSON file.

    Returns:
        Parsed resume as a Python dict.
    """
    doc = pymupdf.open(pdf_path)
    # to_markdown preserves tables far better than to_text
    text = pymupdf4llm.to_markdown(doc)

    raw_sections = split_into_sections(text)

    # Map each detected section header to a canonical field name
    canonical_map: dict[str, str | None] = {
        header: best_match(header, SECTION_ALIASES)
        for header in raw_sections
    }

    result: dict = {
        "roll_number": extract_roll_number(text),
        "cgpa": None,
        "skill_set": {},
        "areas_of_interest": [],
        "projects": [],
        "extra_curricular": [],
    }

    for raw_header, content in raw_sections.items():
        canonical = canonical_map.get(raw_header)

        if canonical == "skill_set":
            result["skill_set"] = parse_skill_table(content)

        elif canonical == "areas_of_interest":
            result["areas_of_interest"] = parse_bullet_list(content)

        elif canonical == "academic_record":
            # Extract CGPA only from the first academic section encountered
            if result["cgpa"] is None:
                result["cgpa"] = extract_cgpa(content)
            # Academic / internship projects may be embedded after the grades table
            academic_projects = extract_project_bullets(content, proj_type="academic")
            result["projects"].extend(academic_projects)

        elif canonical == "projects":
            is_non_academic = bool(
                re.search(r"\bnon[\s\-]+academic\b", raw_header, re.IGNORECASE)
            )
            proj_type = "non-academic" if is_non_academic else "academic"
            result["projects"].extend(
                extract_project_bullets(content, proj_type=proj_type)
            )

        elif canonical == "extra_curricular":
            result["extra_curricular"] = parse_bullet_list(content)

    # Write JSON file if requested
    if output_path:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        with open(out, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2, ensure_ascii=False)
        print(f"✓ JSON written to: {out.resolve()}")

    return result


# ── CLI entry point ────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import sys

    pdf  = sys.argv[1] if len(sys.argv) > 1 else "../Rohit_23PT28.pdf"
    out  = sys.argv[2] if len(sys.argv) > 2 else "resume_parsed.json"

    parsed = parse_resume(pdf, out)
    print(json.dumps(parsed, indent=2, ensure_ascii=False))

"""Document structure: headings, body text and tables, per page.

PDF pages with a text layer use the layout pdfium already knows: the font size (and bold
font names) of every character of the page text, so heading lines are found on the very
same text that is summarized and cited. Tables are found by pdfplumber (ruling lines and
aligned columns); text lines inside a table's area are replaced by one table block that
keeps the rows and columns together. OCR text, Word files and plain text fall back to
text-only rules (numbered or all-caps short lines).

Heading rules (a heading must also look like one: 1-14 words, at most 120 characters,
no closing full stop/comma/semicolon, contains letters):
- its font is at least HEADING_RATIO times the document's body font size, or
- it is bold and not smaller than the body text, or
- (text only) it is numbered like "2.1 Results" / "IV. Methods", or ALL CAPS and short.
Levels come from numbering depth when numbered, otherwise from the font size rank in
the document (largest = 1), capped at 3.
"""
from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field

HEADING_RATIO = 1.15
MAX_HEADING_WORDS = 14
MAX_HEADING_CHARS = 120
_NUMBERED = re.compile(r"^(?:(?P<arabic>\d{1,2}(?:\.\d{1,2}){0,3})\.?|(?P<roman>[IVXLC]{1,6})\.|"
                       r"(?:chapter|section|part)\s+\d+[.:]?)\s+(?P<title>\S.*)$", re.I)


@dataclass(frozen=True)
class Block:
    kind: str  # "heading", "text" or "table"
    text: str
    level: int = 0  # headings: 1 (top) .. 3
    rows: tuple[tuple[str, ...], ...] = ()  # tables: cell text, first row is the header

    def to_dict(self) -> dict:
        data: dict = {"kind": self.kind, "text": self.text}
        if self.level:
            data["level"] = self.level
        if self.rows:
            data["rows"] = [list(r) for r in self.rows]
        return data

    @classmethod
    def from_dict(cls, data: dict) -> "Block":
        return cls(data["kind"], data.get("text", ""), int(data.get("level", 0)),
                   tuple(tuple(str(c) for c in r) for r in data.get("rows") or ()))


# --- tables ---------------------------------------------------------------------------------

def _cell(value) -> str:
    return " ".join(str(value or "").split())


def clean_rows(rows) -> tuple[tuple[str, ...], ...]:
    """Cell text with whitespace collapsed; empty rows and empty trailing columns removed."""
    cleaned = [tuple(_cell(c) for c in row) for row in rows or ()]
    cleaned = [r for r in cleaned if any(r)]
    if not cleaned:
        return ()
    width = max(len(r) for r in cleaned)
    while width and all((r[width - 1] if len(r) >= width else "") == "" for r in cleaned):
        width -= 1
    return tuple(tuple((r + ("",) * width)[:width]) for r in cleaned)


def table_lines(rows: tuple[tuple[str, ...], ...]) -> list[str]:
    """One self-contained line per data row, labelled with the header: 'Year: 2024; Trips: 410,000'.
    A row read on its own then still says what each number is."""
    if not rows:
        return []
    header, body = rows[0], rows[1:]
    if not body or not any(header):
        return ["; ".join(c for c in r if c) for r in rows]
    lines = []
    for row in body:
        parts = [f"{h}: {c}" if h else c for h, c in zip(header, row) if c]
        if parts:
            lines.append("; ".join(parts))
    return lines


def table_block(rows) -> Block | None:
    rows = clean_rows(rows)
    if len(rows) < 2 or max(len(r) for r in rows) < 2:
        return None  # a one-row or one-column "table" is just text
    return Block("table", "\n".join(table_lines(rows)), rows=rows)


# --- headings ---------------------------------------------------------------------------------

def looks_like_heading(text: str) -> bool:
    words = text.split()
    return (0 < len(words) <= MAX_HEADING_WORDS and len(text) <= MAX_HEADING_CHARS
            and text[-1] not in ".,;" and any(ch.isalpha() for ch in text)
            and sum(ch.isdigit() for ch in text) <= len(text) / 2)


def numbering_level(text: str) -> int:
    """2 for '2.1 Results', 1 for '3 Methods' / 'IV. Methods' / 'Chapter 2 ...', 0 if not numbered."""
    match = _NUMBERED.match(text)
    if not match or not match.group("title")[:1].isupper():
        return 0
    if match.group("arabic"):
        return min(match.group("arabic").count(".") + 1, 3)
    return 1


def _text_heading(line: str) -> int:
    """Heading level of a line judged by its text alone, or 0."""
    if not looks_like_heading(line):
        return 0
    level = numbering_level(line)
    if level and len(line.split()) <= 10:
        return level
    letters = [ch for ch in line if ch.isalpha()]
    if len(letters) >= 4 and all(ch.isupper() for ch in letters) and len(line.split()) <= 8:
        return 1
    return 0


_SEPARATOR_ROW = re.compile(r"^\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)*\|?$")


def _pipe_cells(line: str) -> list[str] | None:
    """Cells of a 'a | b | c' table line (as Gemini transcribes tables), else None."""
    if line.count("|") < 1 or _SEPARATOR_ROW.match(line):
        return None
    cells = [c.strip() for c in line.strip().strip("|").split("|")]
    return cells if len(cells) >= 2 else None


def text_blocks(text: str) -> list[Block]:
    """Blocks from plain text (OCR pages, translated text, transcribed images): text-only
    heading rules, and runs of two or more 'a | b' lines as tables."""
    blocks: list[Block] = []
    body: list[str] = []
    rows: list[list[str]] = []

    def end_table() -> None:
        if len(rows) >= 2 and (table := table_block(rows)):
            if body:
                blocks.append(Block("text", "\n".join(body).strip()))
                body.clear()
            blocks.append(table)
        else:
            body.extend(" | ".join(r) for r in rows)
        rows.clear()

    for raw_line in text.split("\n"):
        line = " ".join(raw_line.split())
        if line and _SEPARATOR_ROW.match(line) and rows:
            continue  # the --- line under a markdown header row
        cells = _pipe_cells(line) if line else None
        if cells:
            rows.append(cells)
            continue
        if rows:
            end_table()
        level = _text_heading(line) if line else 0
        if level:
            if body:
                blocks.append(Block("text", "\n".join(body).strip()))
                body = []
            blocks.append(Block("heading", line, level))
        else:
            body.append(raw_line)
    if rows:
        end_table()
    if "\n".join(body).strip():
        blocks.append(Block("text", "\n".join(body).strip()))
    return blocks


# --- PDF layout ---------------------------------------------------------------------------------

@dataclass
class Line:
    text: str
    size: float = 0.0  # median font size of its characters (0 = unknown)
    bold: bool = False
    table: int | None = None  # index into PageLayout.tables when the line lies inside a table
    hidden: bool = False  # invisible to a reader (microscopic, or white instructions): removed


@dataclass
class PageLayout:
    lines: list[Line] = field(default_factory=list)
    tables: list[tuple[tuple[str, ...], ...]] = field(default_factory=list)


def body_size(layouts: list[PageLayout]) -> float:
    """The most common font size, weighted by characters: the document's body text."""
    sizes: Counter = Counter()
    for layout in layouts:
        for line in layout.lines:
            if line.size and line.table is None:
                sizes[round(line.size, 1)] += len(line.text)
    return sizes.most_common(1)[0][0] if sizes else 0.0


def _layout_heading(line: Line, body: float) -> bool:
    if not looks_like_heading(line.text) or not line.size or not body:
        return False
    return line.size >= body * HEADING_RATIO or (line.bold and line.size >= body * 0.95)


def build_blocks(layouts: list[PageLayout]) -> list[list[Block]]:
    """Blocks for every page, with heading levels ranked across the whole document."""
    body = body_size(layouts)
    heading_sizes = sorted({round(l.size, 1) for lay in layouts for l in lay.lines
                            if l.table is None and _layout_heading(l, body)}, reverse=True)

    def level_of(line: Line) -> int:
        numbered = numbering_level(line.text)
        if numbered:
            return numbered
        return min(heading_sizes.index(round(line.size, 1)) + 1, 3) if round(line.size, 1) in heading_sizes else 3

    pages: list[list[Block]] = []
    for layout in layouts:
        blocks: list[Block] = []
        body_lines: list[str] = []
        placed: set[int] = set()

        def flush() -> None:
            if "\n".join(body_lines).strip():
                blocks.append(Block("text", "\n".join(body_lines).strip()))
            body_lines.clear()

        for line in layout.lines:
            if line.table is not None:
                if line.table not in placed:
                    placed.add(line.table)
                    table = table_block(layout.tables[line.table])
                    if table:
                        flush()
                        blocks.append(table)
                continue
            text = " ".join(line.text.split())
            if text and _layout_heading(Line(text, line.size, line.bold), body):
                flush()
                blocks.append(Block("heading", text, level_of(Line(text, line.size))))
            else:
                body_lines.append(line.text)
        flush()
        for index, rows in enumerate(layout.tables):  # a table with no text lines matched
            if index not in placed and (table := table_block(rows)):
                blocks.append(table)
        pages.append(blocks)
    return pages


def blocks_text(blocks: list[Block]) -> str:
    return "\n\n".join(b.text for b in blocks if b.text)

"""Splits document text into sections, each of which becomes one MP3 file."""

import re
from dataclasses import dataclass

from app.constants import MAX_SECTION_CHARS

_NUMBER_WORD = r"(?:\d{1,3}|[IVXLC]+|Birinci|İkinci|Üçüncü|Dördüncü|Beşinci|Altıncı|Yedinci|Sekizinci|Dokuzuncu|Onuncu)"
_UNIT = r"(?:BÖLÜM|Bölüm|KISIM|Kısım)"
_HEADING = re.compile(
    rf"^(?:#{{1,2}}\s+\S.*"
    rf"|{_UNIT}\s+{_NUMBER_WORD}(?:\s*[:.\-–—]\s*.*|\s+[A-ZÇĞİÖŞÜ].*)?"
    rf"|{_NUMBER_WORD}\.?\s+{_UNIT}(?:\s*[:\-–—]\s*.*)?"
    rf"|ÖNSÖZ|Önsöz|GİRİŞ|Giriş|SONUÇ|Sonuç|SONSÖZ|Sonsöz)$"
)
_MIN_BODY_CHARS = 200


@dataclass(frozen=True)
class Section:
    title: str
    text: str


def sections_from_plain_text(text: str) -> list[Section]:
    """Splits plain text or Markdown at heading lines."""
    blocks: list[tuple[str, list[str]]] = [("", [])]
    for line in text.split("\n"):
        stripped = line.strip()
        if len(stripped) <= 80 and not stripped.endswith((".", ",", ";")) and _HEADING.match(stripped):
            title = stripped.lstrip("#").strip()
            # Blank lines keep the heading as its own paragraph, so it is read with a pause.
            blocks.append((title, ["", title, ""]))
        else:
            blocks[-1][1].append(line)
    return [Section(title, "\n".join(lines).strip()) for title, lines in blocks]


def finalize_sections(sections: list[Section], max_chars: int = MAX_SECTION_CHARS) -> list[Section]:
    """Drops empty sections, merges heading-only ones and splits oversized ones."""
    merged: list[Section] = []
    pending: Section | None = None
    for section in sections:
        text = section.text.strip()
        if not text:
            continue
        if pending:
            section = Section(pending.title or section.title, f"{pending.text}\n\n{text}")
            pending = None
        else:
            section = Section(section.title, text)
        if len(section.text) < _MIN_BODY_CHARS:
            pending = section
        else:
            merged.append(section)
    if pending:
        if merged:
            last = merged.pop()
            pending = Section(last.title, f"{last.text}\n\n{pending.text}")
        merged.append(pending)

    result: list[Section] = []
    untitled = 0
    for section in merged:
        parts = split_text(section.text, max_chars)
        title = section.title
        if not title:
            untitled += 1
            title = f"Parça {untitled}"
        for index, part in enumerate(parts, start=1):
            suffix = f" ({index}/{len(parts)})" if len(parts) > 1 else ""
            result.append(Section(title + suffix, part))
    return result


def split_text(text: str, max_chars: int) -> list[str]:
    """Splits text into pieces of at most max_chars, preferring paragraph, then sentence, then word breaks."""
    pieces = []
    while len(text) > max_chars:
        window = text[:max_chars]
        for separator in ("\n\n", ". ", "! ", "? ", "\n", " "):
            index = window.rfind(separator, max_chars // 2)
            if index >= 0:
                cut = index + len(separator)
                break
        else:
            cut = max_chars
        pieces.append(text[:cut].strip())
        text = text[cut:].strip()
    if text:
        pieces.append(text)
    return pieces

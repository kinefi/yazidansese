"""Document text and section extraction for PDF, DOCX, EPUB, TXT and Markdown uploads."""

import os
import posixpath
import re
import zipfile
from collections import Counter
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote
from xml.etree import ElementTree

from app.constants import MAX_EPUB_UNPACKED_MB, MAX_FILE_SIZE_MB, SUPPORTED_DOCUMENT_EXTENSIONS
from app.logger import logger
from app.sections import Section, finalize_sections, sections_from_plain_text


class DocumentProcessingError(ValueError):
    """Raised when an uploaded document cannot be validated or parsed."""


def _resolve_file_path(file_input: object) -> str:
    """Resolves a Gradio file input (str, PathLike, or file-like object) to a path string."""
    if file_input is None:
        return ""
    if isinstance(file_input, os.PathLike):
        return os.fspath(file_input)
    if isinstance(file_input, str):
        return file_input
    if hasattr(file_input, "name") and isinstance(file_input.name, str):
        return file_input.name
    raise DocumentProcessingError("Geçersiz dosya girdisi.")


def _normalize_extracted_text(text: str) -> str:
    """Cleans line endings and redundant whitespace while preserving paragraph breaks."""
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    lines = [line.strip() for line in normalized.split("\n")]
    normalized = "\n".join(lines)
    normalized = re.sub(r"\n{3,}", "\n\n", normalized)
    return normalized.strip()


# ── PDF ───────────────────────────────────────────────────────────────────────


def _strip_headers_and_footers(pages: list[str]) -> list[str]:
    """Removes page numbers and lines repeated at the top or bottom of most pages."""
    split_pages = [[line.strip() for line in page.split("\n") if line.strip()] for page in pages]

    def signature(line: str) -> str:
        return re.sub(r"\d+", "#", line)

    edges = Counter()
    for lines in split_pages:
        if lines:
            edges.update({signature(lines[0]), signature(lines[-1])})
    threshold = max(3, len(pages) * 0.4)
    repeated = {sig for sig, count in edges.items() if count >= threshold}
    page_number = re.compile(r"^(?:[-–—]\s*)?(?:(?:Sayfa|Page)\s+)?\d{1,4}(?:\s*/\s*\d{1,4})?(?:\s*[-–—])?$", re.I)

    def is_noise(line: str) -> bool:
        return signature(line) in repeated or bool(page_number.match(line))

    cleaned = []
    for lines in split_pages:
        while lines and is_noise(lines[0]):
            lines = lines[1:]
        while lines and is_noise(lines[-1]):
            lines = lines[:-1]
        cleaned.append("\n".join(lines))
    return cleaned


def _join_lines(text: str) -> str:
    """Restores paragraph breaks that PDF extraction loses.

    A line that ends a sentence and is clearly shorter than the others ends a paragraph.
    """
    lines = text.split("\n")
    lengths = sorted(len(line) for line in lines if line)
    if not lengths:
        return ""
    typical = lengths[int(len(lengths) * 0.75)]
    output = []
    for line in lines:
        output.append(line)
        if len(line) < typical * 0.75 and line.rstrip().endswith((".", "!", "?", ":", '"', "”")):
            output.append("")
    return "\n".join(output)


def _outline_entries(reader) -> list[tuple[str, int]]:
    """Returns (title, page_index) for the top bookmark level that has at least two entries."""
    try:
        level = reader.outline
        while level:
            top = [item for item in level if not isinstance(item, list)]
            if len(top) >= 2:
                break
            level = next((item for item in level if isinstance(item, list)), [])
        entries = []
        for item in level:
            if isinstance(item, list):
                continue
            page = reader.get_destination_page_number(item)
            if page is not None and page >= 0:
                entries.append((str(item.title).strip(), page))
        return sorted(entries, key=lambda entry: entry[1])
    except Exception as exc:  # Broken outlines are common; fall back to heading detection.
        logger.warning("PDF yer imleri okunamadı: %s", exc)
        return []


def _read_pdf(file_path: str):
    try:
        from pypdf import PdfReader
    except ImportError as exc:
        raise DocumentProcessingError("PDF desteği için 'pypdf' paketi yüklü olmalıdır.") from exc

    try:
        reader = PdfReader(file_path)
    except Exception as exc:
        logger.warning("PDF okunamadı (%s): %s", file_path, exc)
        raise DocumentProcessingError(
            "PDF dosyası okunamadı. Dosya bozuk veya desteklenmeyen biçimde olabilir."
        ) from exc

    if reader.is_encrypted:
        try:
            decrypted = reader.decrypt("")
        except Exception as exc:
            raise DocumentProcessingError("Şifreli PDF dosyaları desteklenmemektedir.") from exc
        if not decrypted:
            raise DocumentProcessingError("Şifreli PDF dosyaları desteklenmemektedir.")

    pages: list[str] = []
    for page_index, page in enumerate(reader.pages):
        try:
            pages.append(page.extract_text() or "")
        except Exception as exc:
            logger.warning("PDF sayfa %d okunurken hata oluştu: %s", page_index + 1, exc)
            pages.append("")  # Keep page indexes aligned with bookmarks.
    return reader, _strip_headers_and_footers(pages)


def _pdf_sections(file_path: str) -> list[Section]:
    reader, pages = _read_pdf(file_path)
    entries = _outline_entries(reader)
    if len(entries) < 2:
        return sections_from_plain_text(_join_lines("\n".join(p for p in pages if p)))

    full_text = ""
    page_starts = []
    for page in pages:
        page_starts.append(len(full_text))
        if page:
            full_text += page + "\n"

    # Start each chapter at its title line if it is on the bookmarked page, else at the page start.
    cuts: list[tuple[int, str]] = []
    for title, page_index in entries:
        start = page_starts[page_index]
        end = start + len(pages[page_index])
        pattern = r"^[ \t]*" + r"\s+".join(map(re.escape, title.split()))
        found = re.compile(pattern, re.I | re.M).search(full_text, start, end) if title else None
        position = found.start() if found else start
        if cuts and position <= cuts[-1][0]:
            continue
        cuts.append((position, title))

    if cuts[0][0] > 0:
        cuts.insert(0, (0, "Başlangıç"))
    boundaries = [position for position, _ in cuts] + [len(full_text)]
    return [
        Section(title, _join_lines(full_text[boundaries[i] : boundaries[i + 1]].strip()))
        for i, (_, title) in enumerate(cuts)
    ]


# ── DOCX ──────────────────────────────────────────────────────────────────────


def _docx_table_text(table) -> str:
    rows = []
    for row in table.rows:
        seen_cells: set[int] = set()
        values = []
        for cell in row.cells:
            if id(cell._tc) in seen_cells:
                continue
            seen_cells.add(id(cell._tc))
            text = " ".join(p.text.strip() for p in cell.paragraphs if p.text.strip())
            if text:
                values.append(text)
        if values:
            rows.append(", ".join(values))
    return "\n\n".join(rows)


def _docx_sections(file_path: str) -> list[Section]:
    try:
        from docx import Document
        from docx.table import Table
        from docx.text.paragraph import Paragraph
    except ImportError as exc:
        raise DocumentProcessingError("DOCX desteği için 'python-docx' paketi yüklü olmalıdır.") from exc

    try:
        document = Document(file_path)
    except Exception as exc:
        logger.warning("DOCX okunamadı (%s): %s", file_path, exc)
        raise DocumentProcessingError(
            "DOCX dosyası okunamadı. Dosya bozuk veya geçerli bir Word belgesi değil."
        ) from exc

    groups: list[tuple[str, list[str]]] = [("", [])]
    has_headings = False
    for block in document.iter_inner_content():
        if isinstance(block, Paragraph):
            text = block.text.strip()
            if not text:
                continue
            # style_id stays "Heading1" even in Turkish Word, where the name is "Başlık 1".
            if block.style is not None and block.style.style_id in ("Heading1", "Heading2"):
                has_headings = True
                groups.append((text, []))
        elif isinstance(block, Table):
            text = _docx_table_text(block)
            if not text:
                continue
        else:
            continue
        groups[-1][1].append(text)

    if not has_headings:
        return sections_from_plain_text("\n\n".join(groups[0][1]))
    return [Section(title, "\n\n".join(blocks)) for title, blocks in groups]


# ── EPUB ──────────────────────────────────────────────────────────────────────


class _XhtmlText(HTMLParser):
    _BLOCKS = {"p", "div", "br", "li", "tr", "h1", "h2", "h3", "h4", "h5", "h6", "blockquote", "section"}
    _SKIPPED = {"head", "script", "style", "nav", "sup"}

    def __init__(self):
        super().__init__()
        self.parts: list[str] = []
        self.heading: list[str] = []
        self._skip_depth = 0
        self._in_heading = False

    def handle_starttag(self, tag, attrs):
        if tag in self._SKIPPED:
            self._skip_depth += 1
        elif tag in self._BLOCKS:
            self.parts.append("\n\n")
            self._in_heading = tag in ("h1", "h2") and not self.heading

    def handle_endtag(self, tag):
        if tag in self._SKIPPED:
            self._skip_depth = max(0, self._skip_depth - 1)
        elif tag in self._BLOCKS:
            self.parts.append("\n\n")
            self._in_heading = False

    def handle_data(self, data):
        if self._skip_depth:
            return
        data = re.sub(r"\s+", " ", data)
        self.parts.append(data)
        if self._in_heading:
            self.heading.append(data)


def _epub_sections(file_path: str) -> list[Section]:
    try:
        with zipfile.ZipFile(file_path) as archive:
            if sum(info.file_size for info in archive.infolist()) > MAX_EPUB_UNPACKED_MB * 1024 * 1024:
                raise DocumentProcessingError("EPUB dosyasının açılmış boyutu çok büyük.")

            container = ElementTree.fromstring(archive.read("META-INF/container.xml"))
            opf_path = container.find(".//{*}rootfile").attrib["full-path"]
            opf = ElementTree.fromstring(archive.read(opf_path))
            manifest = {item.attrib["id"]: item.attrib for item in opf.findall(".//{*}manifest/{*}item")}

            sections = []
            for itemref in opf.findall(".//{*}spine/{*}itemref"):
                item = manifest.get(itemref.attrib.get("idref"))
                if not item or "nav" in item.get("properties", "").split():
                    continue
                name = posixpath.normpath(posixpath.join(posixpath.dirname(opf_path), unquote(item["href"])))
                parser = _XhtmlText()
                parser.feed(archive.read(name).decode("utf-8", errors="replace"))
                title = " ".join("".join(parser.heading).split())
                sections.append(Section(title, _normalize_extracted_text("".join(parser.parts))))
            return sections
    except DocumentProcessingError:
        raise
    except Exception as exc:
        logger.warning("EPUB okunamadı (%s): %s", file_path, exc)
        raise DocumentProcessingError("EPUB dosyası okunamadı. Dosya bozuk veya DRM korumalı olabilir.") from exc


# ── Plain text ────────────────────────────────────────────────────────────────


def _text_sections(file_path: str) -> list[Section]:
    data = Path(file_path).read_bytes()
    encodings = ("utf-16",) if data.startswith((b"\xff\xfe", b"\xfe\xff")) else ("utf-8-sig", "cp1254")
    for encoding in encodings:
        try:
            return sections_from_plain_text(_normalize_extracted_text(data.decode(encoding)))
        except UnicodeDecodeError:
            continue
    raise DocumentProcessingError("Metin dosyasının karakter kodlaması tanınamadı. UTF-8 olarak kaydedin.")


_READERS = {
    ".pdf": _pdf_sections,
    ".docx": _docx_sections,
    ".epub": _epub_sections,
    ".txt": _text_sections,
    ".md": _text_sections,
}


def extract_sections_from_file(file_input: object, max_file_size_mb: float = MAX_FILE_SIZE_MB) -> list[Section]:
    """Validates an uploaded document and returns its readable sections."""
    file_path = _resolve_file_path(file_input)
    if not file_path or not os.path.isfile(file_path):
        raise DocumentProcessingError("Yüklenen dosya bulunamadı.")

    extension = Path(file_path).suffix.lower()
    if extension not in SUPPORTED_DOCUMENT_EXTENSIONS:
        supported_list = ", ".join(SUPPORTED_DOCUMENT_EXTENSIONS)
        raise DocumentProcessingError(
            f"Desteklenmeyen dosya türü: '{extension or 'bilinmiyor'}'. Desteklenen türler: {supported_list}"
        )

    file_size_mb = os.path.getsize(file_path) / (1024 * 1024)
    if file_size_mb > max_file_size_mb:
        raise DocumentProcessingError(
            f"Dosya boyutu çok büyük ({file_size_mb:.1f} MB). Maksimum {max_file_size_mb:g} MB yükleyebilirsiniz."
        )

    sections = finalize_sections(_READERS[extension](file_path))
    if not sections:
        raise DocumentProcessingError(
            "Dosyadan okunabilir metin çıkarılamadı. PDF dosyası yalnızca taranmış görsel içeriyor olabilir."
        )
    logger.info(
        "Document extracted: filename=%s sections=%d chars=%d",
        Path(file_path).name,
        len(sections),
        sum(len(s.text) for s in sections),
    )
    return sections

"""Document text extraction utilities for PDF and DOCX uploads."""

import os
import re
from dataclasses import dataclass
from pathlib import Path

from app.constants import MAX_CHARS, MAX_FILE_SIZE_MB, SUPPORTED_DOCUMENT_EXTENSIONS
from app.logger import logger


class DocumentProcessingError(ValueError):
    """Raised when an uploaded document cannot be validated or parsed."""


@dataclass(frozen=True)
class ExtractedDocument:
    """Result of extracting readable text from an uploaded PDF or DOCX file."""

    text: str
    filename: str
    char_count: int
    original_char_count: int
    truncated: bool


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


def _truncate_text(text: str, max_chars: int) -> str:
    """Truncates text to at most max_chars, preferring a clean sentence or word boundary."""
    if len(text) <= max_chars:
        return text

    window_start = max(0, max_chars - 150)
    candidate = text[:max_chars]

    for sep in ("\n\n", ". ", "! ", "? ", "\n", " "):
        idx = candidate.rfind(sep, window_start)
        if idx > 0:
            end_idx = idx + (1 if sep in (". ", "! ", "? ") else 0)
            return candidate[:end_idx].rstrip()

    return candidate.rstrip()


def extract_text_from_pdf(file_path: str) -> str:
    """Extracts text from all pages of a PDF file using pypdf."""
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
            page_text = page.extract_text() or ""
        except Exception as exc:
            logger.warning("PDF sayfa %d okunurken hata oluştu: %s", page_index + 1, exc)
            continue
        cleaned_page = page_text.strip()
        if cleaned_page:
            pages.append(cleaned_page)

    return "\n\n".join(pages)


def extract_text_from_docx(file_path: str) -> str:
    """Extracts text from paragraphs and tables of a DOCX file in document order."""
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

    blocks: list[str] = []
    for block in document.iter_inner_content():
        if isinstance(block, Paragraph):
            paragraph_text = block.text.strip()
            if paragraph_text:
                blocks.append(paragraph_text)
        elif isinstance(block, Table):
            table_rows: list[str] = []
            for row in block.rows:
                seen_cells: set[int] = set()
                row_values: list[str] = []
                for cell in row.cells:
                    cell_id = id(cell._tc)
                    if cell_id in seen_cells:
                        continue
                    seen_cells.add(cell_id)
                    cell_text = " ".join(p.text.strip() for p in cell.paragraphs if p.text.strip())
                    if cell_text:
                        row_values.append(cell_text)
                if row_values:
                    table_rows.append(", ".join(row_values))
            if table_rows:
                blocks.append("\n".join(table_rows))

    return "\n\n".join(blocks)


def extract_text_from_file(
    file_input: object,
    max_chars: int | None = MAX_CHARS,
    max_file_size_mb: float = MAX_FILE_SIZE_MB,
) -> ExtractedDocument:
    """Validates and extracts readable text from an uploaded PDF or DOCX document."""
    file_path = _resolve_file_path(file_input)
    if not file_path or not os.path.isfile(file_path):
        raise DocumentProcessingError("Yüklenen dosya bulunamadı.")

    filename = Path(file_path).name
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

    if extension == ".pdf":
        raw_text = extract_text_from_pdf(file_path)
    else:
        raw_text = extract_text_from_docx(file_path)

    normalized_text = _normalize_extracted_text(raw_text)
    if not normalized_text:
        raise DocumentProcessingError(
            "Dosyadan okunabilir metin çıkarılamadı. PDF dosyası yalnızca taranmış görsel içeriyor olabilir."
        )

    original_char_count = len(normalized_text)
    truncated = False
    final_text = normalized_text

    if max_chars is not None and original_char_count > max_chars:
        final_text = _truncate_text(normalized_text, max_chars)
        truncated = True

    logger.info(
        "Document extracted: filename=%s original_chars=%d final_chars=%d truncated=%s",
        filename,
        original_char_count,
        len(final_text),
        truncated,
    )

    return ExtractedDocument(
        text=final_text,
        filename=filename,
        char_count=len(final_text),
        original_char_count=original_char_count,
        truncated=truncated,
    )

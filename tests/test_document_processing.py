import sys
import types
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import docx

from app.document_processing import (
    DocumentProcessingError,
    extract_sections_from_file,
)


class _FakePage:
    def __init__(self, text: str | None):
        self._text = text

    def extract_text(self) -> str | None:
        return self._text


class _FakePdfReader:
    def __init__(self, pages: list[str | None], is_encrypted: bool = False, decrypt_result: int = 0):
        self.pages = [_FakePage(p) for p in pages]
        self.is_encrypted = is_encrypted
        self._decrypt_result = decrypt_result

    def decrypt(self, _password: str) -> int:
        return self._decrypt_result


def _text_of(path, **kwargs) -> str:
    return "\n\n".join(section.text for section in extract_sections_from_file(path, **kwargs))


class DocumentProcessingTests(unittest.TestCase):
    def test_docx_preserves_order_turkish_and_tables(self):
        with TemporaryDirectory() as tmp_dir:
            file_path = Path(tmp_dir) / "ornek.docx"
            doc = docx.Document()
            doc.add_paragraph("Merhaba İstanbul! Şiir ve çağdaş Türkçe metin.")
            table = doc.add_table(rows=2, cols=2)
            table.cell(0, 0).text = "Başlık"
            table.cell(0, 1).text = "Açıklama"
            merged = table.cell(1, 0).merge(table.cell(1, 1))
            merged.text = "Birleştirilmiş hücre"
            doc.add_paragraph("Son paragraf.")
            doc.save(file_path)

            self.assertEqual(
                _text_of(str(file_path)),
                "Merhaba İstanbul! Şiir ve çağdaş Türkçe metin.\n\n"
                "Başlık, Açıklama\n\n"
                "Birleştirilmiş hücre\n\n"
                "Son paragraf.",
            )

    def test_extract_text_from_file_rejects_unsupported_extension(self):
        with TemporaryDirectory() as tmp_dir:
            file_path = Path(tmp_dir) / "not.rtf"
            file_path.write_text("Merhaba", encoding="utf-8")

            with self.assertRaises(DocumentProcessingError) as ctx:
                extract_sections_from_file(str(file_path))
            self.assertIn("Desteklenmeyen dosya türü", str(ctx.exception))

    def test_extract_text_from_file_rejects_missing_file(self):
        with self.assertRaises(DocumentProcessingError):
            extract_sections_from_file("/olmayan/dosya.pdf")

    def test_extract_text_from_file_rejects_oversized_file(self):
        with TemporaryDirectory() as tmp_dir:
            file_path = Path(tmp_dir) / "buyuk.docx"
            file_path.write_bytes(b"0" * 2048)

            with self.assertRaises(DocumentProcessingError) as ctx:
                extract_sections_from_file(str(file_path), max_file_size_mb=0.001)
            self.assertIn("Dosya boyutu çok büyük", str(ctx.exception))

    def test_extract_text_from_file_rejects_empty_docx(self):
        with TemporaryDirectory() as tmp_dir:
            file_path = Path(tmp_dir) / "bos.docx"
            doc = docx.Document()
            doc.add_paragraph("   ")
            doc.save(file_path)

            with self.assertRaises(DocumentProcessingError) as ctx:
                extract_sections_from_file(str(file_path))
            self.assertIn("okunabilir metin çıkarılamadı", str(ctx.exception))

    def test_extract_text_from_file_rejects_corrupt_docx(self):
        with TemporaryDirectory() as tmp_dir:
            file_path = Path(tmp_dir) / "bozuk.docx"
            file_path.write_bytes(b"not a valid docx zip")

            with self.assertRaises(DocumentProcessingError) as ctx:
                extract_sections_from_file(str(file_path))
            self.assertIn("DOCX dosyası okunamadı", str(ctx.exception))

    def test_extract_text_from_pdf_multi_page(self):
        fake_pypdf = types.ModuleType("pypdf")
        fake_pypdf.PdfReader = lambda _path: _FakePdfReader(["Sayfa bir metni.", "  ", "Sayfa üç metni."])

        original = sys.modules.get("pypdf")
        sys.modules["pypdf"] = fake_pypdf
        try:
            with TemporaryDirectory() as tmp_dir:
                pdf_path = Path(tmp_dir) / "belge.pdf"
                pdf_path.write_bytes(b"%PDF-1.4\n")

                text = _text_of(str(pdf_path))
                self.assertIn("Sayfa bir metni.", text)
                self.assertIn("Sayfa üç metni.", text)
        finally:
            if original is None:
                sys.modules.pop("pypdf", None)
            else:
                sys.modules["pypdf"] = original

    def test_extract_text_from_pdf_encrypted_rejected(self):
        fake_pypdf = types.ModuleType("pypdf")
        fake_pypdf.PdfReader = lambda _path: _FakePdfReader([], is_encrypted=True, decrypt_result=0)

        original = sys.modules.get("pypdf")
        sys.modules["pypdf"] = fake_pypdf
        try:
            with TemporaryDirectory() as tmp_dir, self.assertRaises(DocumentProcessingError) as ctx:
                pdf_path = Path(tmp_dir) / "gizli.pdf"
                pdf_path.write_bytes(b"%PDF-1.4\n")
                extract_sections_from_file(str(pdf_path))
            self.assertIn("Şifreli PDF", str(ctx.exception))
        finally:
            if original is None:
                sys.modules.pop("pypdf", None)
            else:
                sys.modules["pypdf"] = original

    def test_extract_text_from_pdf_empty_pages_rejected(self):
        fake_pypdf = types.ModuleType("pypdf")
        fake_pypdf.PdfReader = lambda _path: _FakePdfReader(["", None])

        original = sys.modules.get("pypdf")
        sys.modules["pypdf"] = fake_pypdf
        try:
            with TemporaryDirectory() as tmp_dir:
                pdf_path = Path(tmp_dir) / "taranmis.pdf"
                pdf_path.write_bytes(b"%PDF-1.4\n")

                with self.assertRaises(DocumentProcessingError) as ctx:
                    extract_sections_from_file(str(pdf_path))
                self.assertIn("okunabilir metin çıkarılamadı", str(ctx.exception))
        finally:
            if original is None:
                sys.modules.pop("pypdf", None)
            else:
                sys.modules["pypdf"] = original

    def test_extract_text_from_file_supports_file_object_with_name(self):
        with TemporaryDirectory() as tmp_dir:
            file_path = Path(tmp_dir) / "nesne.docx"
            doc = docx.Document()
            doc.add_paragraph("Dosya nesnesi testi.")
            doc.save(file_path)

            file_obj = types.SimpleNamespace(name=str(file_path))
            self.assertEqual(_text_of(file_obj), "Dosya nesnesi testi.")


if __name__ == "__main__":
    unittest.main()

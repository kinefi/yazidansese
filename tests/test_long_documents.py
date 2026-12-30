import os
import re
import subprocess
import zipfile

import docx
import numpy as np
import pytest
from pydub import AudioSegment

from app import jobs
from app.document_processing import _XhtmlText, extract_sections_from_file
from app.engines import DEFAULT_ENGINE, ENGINES, EdgeEngine, turkish_lower
from app.sections import Section, finalize_sections, sections_from_plain_text, split_text
from app.text_processing import clean_text, convert_numbers_to_words

BODY = "Bu bölümün metni burada yer alıyor ve yeterince uzun olmalı. " * 6


@pytest.mark.parametrize(
    "source, expected",
    [
        ("1.000 kişi", "bin kişi"),
        ("2.500.000", "ikimilyonbeşyüzbin"),
        ("3,05", "üç virgül sıfır beş"),
        ("12.03.2024", "oniki Mart ikibinyirmidört"),
        ("saat 14.30'da", "saat ondört otuz'da"),
        ("09:05", "dokuz sıfır beş"),
        ("sürüm 1.2.3", "sürüm bir nokta iki nokta üç"),
        ("2. Bölüm", "ikinci Bölüm"),
        ("Yıl 2024.", "Yıl ikibinyirmidört."),
    ],
)
def test_turkish_numbers(source, expected):
    assert convert_numbers_to_words(source) == expected


def test_clean_text_keeps_paragraphs_and_joins_hyphenation():
    assert clean_text("BÖLÜM\n\nBu kita-\nbın\nsayfası.") == "BÖLÜM\nBu kitabın sayfası."


def test_plain_text_is_split_at_headings():
    text = f"Önsöz\n\n{BODY}\n\nBÖLÜM 1\n{BODY}\n\n## İkinci Kısım\n{BODY}"
    sections = finalize_sections(sections_from_plain_text(text))
    assert [s.title for s in sections] == ["Önsöz", "BÖLÜM 1", "İkinci Kısım"]


def test_long_sections_are_split_without_losing_words():
    text = "Kısa bir cümle daha. " * 500
    pieces = split_text(text, 1000)
    assert all(len(p) <= 1000 for p in pieces)
    assert " ".join(pieces).split() == text.split()
    titles = [s.title for s in finalize_sections([Section("A", text)], max_chars=6000)]
    assert titles == ["A (1/2)", "A (2/2)"]


def test_docx_headings_become_sections(tmp_path):
    document = docx.Document()
    for title in ("Giriş", "Sonuç"):
        document.add_heading(title, level=1)
        document.add_paragraph(BODY)
    path = tmp_path / "a.docx"
    document.save(path)
    assert [s.title for s in extract_sections_from_file(str(path))] == ["Giriş", "Sonuç"]


def test_epub_chapters(tmp_path):
    path = tmp_path / "kitap.epub"
    opf = (
        '<package xmlns="http://www.idpf.org/2007/opf"><manifest>'
        '<item id="a" href="a.xhtml"/><item id="b" href="b.xhtml"/></manifest>'
        '<spine><itemref idref="a"/><itemref idref="b"/></spine></package>'
    )
    container = (
        '<container xmlns="urn:oasis:names:tc:opendocument:xmlns:container">'
        '<rootfiles><rootfile full-path="O/c.opf"/></rootfiles></container>'
    )
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("META-INF/container.xml", container)
        archive.writestr("O/c.opf", opf)
        for name in ("a", "b"):
            archive.writestr(f"O/{name}.xhtml", f"<html><body><h1>Bölüm {name}</h1><p>{BODY}</p></body></html>")
    assert [s.title for s in extract_sections_from_file(str(path))] == ["Bölüm a", "Bölüm b"]


def test_pdf_bookmarks_become_sections_and_headers_are_removed(tmp_path):
    canvas = pytest.importorskip("reportlab.pdfgen.canvas")
    path = str(tmp_path / "a.pdf")
    pdf = canvas.Canvas(path)
    for number in range(1, 5):
        pdf.bookmarkPage(f"p{number}")
        pdf.addOutlineEntry(f"Chapter {number}", f"p{number}")
        pdf.drawString(50, 800, "Running Header")
        pdf.drawString(50, 750, f"Chapter {number}")
        for line in range(5):
            pdf.drawString(50, 700 - line * 20, "This is an ordinary line of body text in the chapter.")
        pdf.drawString(300, 30, str(number))
        pdf.showPage()
    pdf.save()
    sections = extract_sections_from_file(path)
    assert [s.title for s in sections] == [f"Chapter {n}" for n in range(1, 5)]
    assert not any("Running Header" in s.text for s in sections)


@pytest.fixture(autouse=True)
def _no_nltk_download(monkeypatch):
    monkeypatch.setattr("nltk.sent_tokenize", lambda text, language: re.split(r"(?<=[.!?]) ", text))


class _FakeEngine:
    sample_rate = 16000

    def __init__(self, fail_on: str | None = None):
        self.fail_on = fail_on

    def speak(self, chunk, voice):
        if self.fail_on and self.fail_on in chunk:
            raise RuntimeError("boom")
        return np.zeros(1600, dtype=np.float32)


def test_job_resumes_after_failure(tmp_path):
    sections = [Section("Bir", "Elma."), Section("İki", "Armut."), Section("Boş", "123")]
    directory = str(tmp_path / "job")

    with pytest.raises(RuntimeError):
        list(jobs.run_job(sections, [0, 1], directory, _FakeEngine(fail_on="Armut"), "v", normalize=False))
    assert [f for f in os.listdir(directory)] == ["001-Bir.mp3"]  # no partial files

    last = list(jobs.run_job(sections, [0, 1], directory, _FakeEngine(), "v", normalize=False))[-1]
    assert [os.path.basename(f) for f in last.files] == ["001-Bir.mp3", "002-Iki.mp3"]
    assert last.reused == 1

    with zipfile.ZipFile(jobs.build_zip(last.files, directory)) as archive:
        assert archive.namelist() == ["001-Bir.mp3", "002-Iki.mp3"]


def test_stopping_a_job_leaves_no_partial_file(tmp_path):
    directory = str(tmp_path / "job")
    run = jobs.run_job([Section("A", "Bir cümle. " * 200)], [0], directory, _FakeEngine(), "v", normalize=False)
    next(run)
    run.close()
    assert os.listdir(directory) == []


def test_prune_keeps_active_job(tmp_path):
    for name in ("old", "current"):
        (tmp_path / name).mkdir()
        (tmp_path / name / "a.mp3").write_bytes(b"0" * 2048)
    jobs.prune_jobs(str(tmp_path), 0.001, keep=str(tmp_path / "current"), min_idle_seconds=0)
    assert os.listdir(tmp_path) == ["current"]


def test_turkish_lowercase():
    assert turkish_lower("IŞIK İstanbul") == "ışık istanbul"


def test_every_engine_lists_voices():
    assert all(engine.voices and engine.label for engine in ENGINES.values())


def test_default_engine_is_meta():
    assert DEFAULT_ENGINE == "mms"


def test_edge_engine_decodes_audio_and_shortens_pauses(monkeypatch):
    command = [
        AudioSegment.converter, "-loglevel", "error", "-f", "lavfi", "-i",
        "aevalsrc='if(between(t,1,2.5),0,0.5*sin(2*PI*300*t))':d=3.5:s=24000", "-f", "mp3", "pipe:1",
    ]  # fmt: skip
    mp3 = subprocess.run(command, capture_output=True, check=True).stdout
    monkeypatch.setattr(EdgeEngine, "_download", lambda self, text, voice: mp3)
    audio = EdgeEngine().speak("Merhaba.", "tr-TR-EmelNeural")
    assert 2.3 < len(audio) / EdgeEngine.sample_rate < 3.0  # 3.5 s with a 1.5 s pause in the input


def test_pdf_footnotes_and_page_numbers_are_removed(tmp_path):
    canvas = pytest.importorskip("reportlab.pdfgen.canvas")
    path = str(tmp_path / "d.pdf")
    pdf = canvas.Canvas(path)
    for number in range(1, 4):
        pdf.setFont("Helvetica", 12)
        word = ["alpha", "bravo", "charlie"][number - 1]
        for line in range(12):
            pdf.drawString(50, 750 - line * 18, f"Line {line} of page {word} has enough ordinary words in it.")
        pdf.drawString(50, 500, "A claim")
        pdf.setFont("Helvetica", 7)
        pdf.drawString(50 + pdf.stringWidth("A claim", "Helvetica", 12), 505, "7")
        pdf.setFont("Helvetica", 12)
        pdf.drawString(100, 500, "continues here.")
        pdf.setFont("Helvetica", 8)
        pdf.drawString(50, 120, "7 Footnote explaining the claim in small print.")
        pdf.drawString(50, 108, "Second line of the same footnote.")
        pdf.setFont("Helvetica", 12)
        pdf.drawString(300, 30, str(40 + number))
        pdf.showPage()
    pdf.save()
    text = " ".join(s.text for s in extract_sections_from_file(path))
    assert "A claim continues here." in text
    assert "Footnote" not in text and "Second line" not in text
    assert not re.search(r"4[123]|claim ?7", text)


def test_epub_and_markdown_footnotes_are_removed(tmp_path):
    parser = _XhtmlText()
    parser.feed('<p>Metin<a epub:type="noteref">1</a> sürer.</p><aside epub:type="footnote"><p>Not.</p></aside>')
    assert " ".join("".join(parser.parts).split()) == "Metin sürer."
    path = tmp_path / "a.md"
    path.write_text(f"{BODY} Kanıt[^1].\n\n[^1]: Dipnot metni.\n", encoding="utf-8")
    text = extract_sections_from_file(str(path))[0].text
    assert "Kanıt." in text and "Dipnot" not in text


def test_timed_job_splits_by_duration_and_resumes(tmp_path):
    sections = [Section("Bir", "Elma yedim. " * 100), Section("İki", "Armut aldım. " * 100)]

    class Second(_FakeEngine):
        def speak(self, chunk, voice):
            super().speak(chunk, voice)
            return np.zeros(self.sample_rate, dtype=np.float32)  # one second per chunk

    directory = str(tmp_path / "job")
    run = jobs.run_timed_job(sections, [0, 1], directory, Second(), "v", False, minutes=2 / 60)
    for progress in run:
        if progress.files:
            break
    run.close()
    assert not [f for f in os.listdir(directory) if f.endswith(".part")]
    last = list(jobs.run_timed_job(sections, [0, 1], directory, Second(), "v", False, minutes=2 / 60))[-1]
    assert last.reused == 1 and last.chunk == last.chunk_count
    assert len(last.files) == (last.chunk_count + 1) // 2  # two one-second chunks per file


def test_merge_joins_files_in_order(tmp_path):
    files = []
    for index, seconds in enumerate((1, 2)):
        path = tmp_path / f"{index}-o'nun.mp3"
        command = [AudioSegment.converter, "-loglevel", "error", "-f", "lavfi", "-i", f"sine=d={seconds}", str(path)]
        subprocess.run(command, check=True)
        files.append(str(path))
    merged = jobs.merge_mp3(files, str(tmp_path / "jobs"))
    assert 2.9 < len(AudioSegment.from_mp3(merged)) / 1000 < 3.3
    assert os.listdir(os.path.dirname(merged)) == ["birlesik.mp3"]


def test_pocket_starts_with_female_3():
    assert ENGINES["pocket"].default_voice == "female_3"
    assert "female_3" in ENGINES["pocket"].voices.values()

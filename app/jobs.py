"""A job turns the sections of one document into MP3 files that survive restarts."""

import hashlib
import json
import os
import re
import shutil
import subprocess
import tempfile
import time
import unicodedata
import zipfile
from collections.abc import Iterator
from contextlib import closing
from dataclasses import dataclass

from pydub import AudioSegment

from app.audio_synthesis import synthesize_to_mp3
from app.logger import logger
from app.sections import Section
from app.text_processing import chunk_text, clean_text

SEED = 42
FORMAT_VERSION = "3"  # Bump when text cleaning or audio output changes, to invalidate old files.


@dataclass(frozen=True)
class Progress:
    section_index: int  # 0-based position among the selected sections
    section_count: int
    title: str
    chunk: int
    chunk_count: int
    files: list[str]  # Finished MP3 files so far
    reused: int  # How many of them were already on disk
    skipped: int  # Sections with nothing to read


def _slug(title: str) -> str:
    ascii_title = unicodedata.normalize("NFKD", title.replace("ı", "i")).encode("ascii", "ignore").decode()
    return re.sub(r"[^A-Za-z0-9]+", "-", ascii_title).strip("-")[:50] or "bolum"


def job_directory(jobs_dir: str, sections: list[Section], model_id: str, normalize: bool) -> str:
    digest = hashlib.sha256(f"{FORMAT_VERSION}|{model_id}|{normalize}".encode())
    for section in sections:
        digest.update(f"\0{section.title}\0{section.text}".encode())
    return os.path.join(jobs_dir, digest.hexdigest()[:24])


def run_job(
    sections: list[Section],
    selected: list[int],
    directory: str,
    engine,
    voice: str,
    normalize: bool,
) -> Iterator[Progress]:
    """Synthesizes the selected sections one by one, skipping those already on disk."""
    os.makedirs(directory, exist_ok=True)
    files: list[str] = []
    reused = skipped = 0
    total = len(selected)
    for position, index in enumerate(selected):
        section = sections[index]
        os.utime(directory)  # Marks the job as active for prune_jobs.
        path = os.path.join(directory, f"{index + 1:03d}-{_slug(section.title)}.mp3")

        if os.path.exists(path):
            files.append(path)
            reused += 1
            yield Progress(position, total, section.title, 1, 1, list(files), reused, skipped)
            continue

        chunks = chunk_text(clean_text(section.text, normalize=normalize), max_chars=getattr(engine, "max_chars", 500))
        if not any(character.isalpha() for chunk in chunks for character in chunk):
            skipped += 1
            yield Progress(position, total, section.title, 1, 1, list(files), reused, skipped)
            continue

        logger.info("Section %d: chunks=%d", index + 1, len(chunks))
        # closing() removes the partial file as soon as the job itself is closed.
        with closing(synthesize_to_mp3(chunks, engine, voice, SEED, path)) as synthesis:
            for done in synthesis:
                yield Progress(position, total, section.title, done, len(chunks), list(files), reused, skipped)
        files.append(path)
        yield Progress(position, total, section.title, len(chunks), len(chunks), list(files), reused, skipped)


def run_timed_job(
    sections: list[Section],
    selected: list[int],
    directory: str,
    engine,
    voice: str,
    normalize: bool,
    minutes: float,
) -> Iterator[Progress]:
    """
    Reads the selected sections as one text and starts a new MP3 about every `minutes` minutes.

    Files end at sentence boundaries, so each runs slightly over. A manifest records where each
    finished file stops, which is where an interrupted job continues. In the yielded Progress,
    section_count is 0, section_index is the file number and chunk counts cover the whole text.
    """
    os.makedirs(directory, exist_ok=True)
    chunks: list[tuple[str, str]] = []
    for index in selected:
        section = sections[index]
        for chunk in chunk_text(clean_text(section.text, normalize=normalize), max_chars=500):
            if any(character.isalpha() for character in chunk):
                chunks.append((section.title, chunk))

    manifest_path = os.path.join(directory, "manifest.json")
    done_parts: list[list] = []
    if os.path.exists(manifest_path):
        with open(manifest_path, encoding="utf-8") as handle:
            for name, end in json.load(handle):
                if not os.path.exists(os.path.join(directory, name)):
                    break
                done_parts.append([name, end])

    files = [os.path.join(directory, name) for name, _ in done_parts]
    reused = len(files)
    start = done_parts[-1][1] if done_parts else 0
    if files:
        yield Progress(reused - 1, 0, "", start, len(chunks), list(files), reused, 0)

    while start < len(chunks):
        os.utime(directory)
        title = chunks[start][0]
        name = f"{len(files) + 1:03d}-{_slug(title)}.mp3"
        path = os.path.join(directory, name)
        rest = [chunk for _, chunk in chunks[start:]]
        done = 0
        with closing(synthesize_to_mp3(rest, engine, voice, SEED, path, max_seconds=minutes * 60)) as synthesis:
            for done in synthesis:
                yield Progress(len(files), 0, title, start + done, len(chunks), list(files), reused, 0)
        start += done
        files.append(path)
        done_parts.append([name, start])
        with open(manifest_path + ".part", "w", encoding="utf-8") as handle:
            json.dump(done_parts, handle)
        os.replace(manifest_path + ".part", manifest_path)
        yield Progress(len(files) - 1, 0, title, start, len(chunks), list(files), reused, 0)


def build_zip(files: list[str], directory: str) -> str:
    """Packs the finished MP3 files; MP3 is already compressed, so they are only stored."""
    names = "|".join(os.path.basename(f) for f in files)
    path = os.path.join(directory, f"tum-mp3-{hashlib.sha256(names.encode()).hexdigest()[:8]}.zip")
    if not os.path.exists(path):
        handle, part_path = tempfile.mkstemp(suffix=".part", dir=directory)
        os.close(handle)
        with zipfile.ZipFile(part_path, "w", zipfile.ZIP_STORED) as archive:
            for file in files:
                archive.write(file, os.path.basename(file))
        os.replace(part_path, path)
    return path


def merge_mp3(files: list[str], jobs_dir: str) -> str:
    """Joins MP3 files in order into one, without re-encoding or loading them into memory."""
    key = "|".join(f"{os.path.abspath(f)}:{os.path.getsize(f)}" for f in files)
    directory = os.path.join(jobs_dir, "birlesik-" + hashlib.sha256(key.encode()).hexdigest()[:24])
    os.makedirs(directory, exist_ok=True)
    os.utime(directory)
    path = os.path.join(directory, "birlesik.mp3")
    if os.path.exists(path):
        return path

    with tempfile.TemporaryDirectory(dir=directory) as work:
        list_path = os.path.join(work, "liste.txt")
        with open(list_path, "w", encoding="utf-8") as handle:
            for file in files:
                escaped = os.path.abspath(file).replace("'", "'\\''")
                handle.write(f"file '{escaped}'\n")
        part_path = os.path.join(work, "birlesik.mp3")
        command = [
            AudioSegment.converter, "-y", "-loglevel", "error",
            "-f", "concat", "-safe", "0", "-i", list_path, "-c", "copy", part_path,
        ]  # fmt: skip
        subprocess.run(command, check=True)
        os.replace(part_path, path)
    return path


def prune_jobs(jobs_dir: str, max_size_mb: float, keep: str | None = None, min_idle_seconds: int = 3600) -> None:
    """Deletes whole jobs, oldest first, while the cache is too big. Recently used jobs are never touched."""
    if not os.path.isdir(jobs_dir):
        return
    jobs = []
    total = 0
    for entry in os.scandir(jobs_dir):
        if entry.is_dir():
            size = sum(f.stat().st_size for f in os.scandir(entry.path) if f.is_file())
            jobs.append((entry.stat().st_mtime, size, entry.path))
            total += size
    for modified, size, path in sorted(jobs):
        if total <= max_size_mb * 1024 * 1024:
            break
        if path == keep or time.time() - modified < min_idle_seconds:
            continue
        shutil.rmtree(path, ignore_errors=True)
        total -= size

import json
import os
import re
import unicodedata
from functools import lru_cache

import nltk
import requests
from num2words import num2words

from app.logger import logger

from .constants import ACRONYMS_URL


def _load_acronyms_from_json(file_path: str) -> dict:
    """Loads acronyms from a JSON file."""
    if not os.path.exists(file_path):
        logger.warning(f"Acronym file not found at {file_path}. Using an empty dictionary.")
        return {}
    try:
        with open(file_path, encoding='utf-8') as f:
            return json.load(f)
    except (json.JSONDecodeError, OSError) as e:
        logger.error(f"Error loading acronyms from {file_path}: {e}. Using an empty dictionary.")
        return {}

@lru_cache(maxsize=1)
def _load_acronyms_from_url(url: str) -> dict:
    """Loads acronyms from a remote JSON file with caching."""
    try:
        response = requests.get(url, timeout=10)
        response.raise_for_status()  # Raise an exception for bad status codes
        return response.json()
    except (requests.RequestException, json.JSONDecodeError) as e:
        logger.error(f"Error fetching or decoding acronyms from {url}: {e}. Using an empty dictionary.")
        return {}

def expand_acronyms(text: str, acronym_dict: dict) -> str:
    """Expands common acronyms based on a predefined dictionary."""
    # Sort acronyms by length in descending order to handle cases like "ABD" before "AB"
    sorted_acronyms = sorted(acronym_dict.keys(), key=len, reverse=True)
    for acronym in sorted_acronyms:
        if not acronym:
            continue
        
        escaped = re.escape(acronym)
        start_boundary = r'\b' if acronym[0].isalnum() else r'(?<!\w)'
        end_boundary = r'\b' if acronym[-1].isalnum() else r'(?!\w)'
        pattern = start_boundary + escaped + end_boundary
        
        # Determine case-sensitivity:
        # - Acronyms starting with an uppercase letter (TBMM, Dr., Bul.) → case-sensitive.
        #   This prevents lowercase words like 'bul' matching 'Bul.' → 'Bulvarı'.
        # - Purely lowercase abbreviations (vb., age., bkz.) → case-insensitive so
        #   they match regardless of how the user typed them.
        starts_upper = acronym[0].isupper() if acronym[0].isalpha() else False
        flags = 0 if starts_upper else re.IGNORECASE
        text = re.sub(pattern, acronym_dict[acronym], text, flags=flags)
    return text

# Download NLTK data for sentence tokenization
def setup_nltk():
    # Ensure both the base Punkt tokenizer and the language-specific Punkt tab data are installed.
    # Turkish sentence tokenization requires punkt_tab for the Turkish model.
    required_packages = [
        ("tokenizers/punkt", "punkt"),
        ("tokenizers/punkt_tab", "punkt_tab"),
    ]
    for resource, package in required_packages:
        try:
            nltk.data.find(resource)
        except LookupError:
            nltk.download(package)


_MONTHS = (
    "Ocak", "Şubat", "Mart", "Nisan", "Mayıs", "Haziran",
    "Temmuz", "Ağustos", "Eylül", "Ekim", "Kasım", "Aralık",
)


def _cardinal(digits: str) -> str:
    """Spells out a string of digits, keeping leading zeros audible."""
    zeros = len(digits) - len(digits.lstrip("0"))
    if zeros == len(digits):
        zeros -= 1
    return " ".join(["sıfır"] * zeros + [num2words(int(digits[zeros:]), lang="tr")])


def _replace_date(match: re.Match) -> str:
    day, month, year = (int(group) for group in match.groups())
    if not (1 <= day <= 31 and 1 <= month <= 12):
        return match.group(0)
    return f"{num2words(day, lang='tr')} {_MONTHS[month - 1]} {num2words(year, lang='tr')}"


def _replace_time(match: re.Match) -> str:
    prefix, hour, minute = match.group(1) or "", match.group(2), match.group(3)
    spoken = num2words(int(hour), lang="tr")
    if minute != "00":
        spoken += " " + _cardinal(minute)
    return prefix + spoken


def _replace_number(match: re.Match) -> str:
    integer_part, _, decimal_part = match.group(0).partition(",")
    words = _cardinal(integer_part.replace(".", ""))
    if decimal_part:
        words += " virgül " + _cardinal(decimal_part)
    return words


def convert_numbers_to_words(text: str) -> str:
    """Converts Turkish-formatted numbers, dates and times to words.

    "." separates thousands and "," marks decimals.
    """
    # Dates: 12.03.2024 or 12/03/2024
    text = re.sub(r"\b(\d{1,2})[./](\d{1,2})[./](\d{4})\b", _replace_date, text)
    # Times: 14:30 anywhere, 14.30 only after the word "saat"
    text = re.sub(r"\b()([01]?\d|2[0-3]):([0-5]\d)\b", _replace_time, text)
    text = re.sub(r"\b([Ss]aat\s+)([01]?\d|2[0-3])\.([0-5]\d)\b", _replace_time, text)
    # Ordinals before common heading words: "2. Bölüm" -> "ikinci Bölüm"
    text = re.sub(
        r"\b(\d{1,3})\.\s+(?=(?:Bölüm|BÖLÜM|Kısım|KISIM|yüzyıl)\b)",
        lambda m: num2words(int(m.group(1)), to="ordinal", lang="tr") + " ",
        text,
    )
    # Dotted sequences such as version numbers: 1.2.3 -> "bir nokta iki nokta üç"
    text = re.sub(
        r"\b(?!\d{1,3}(?:\.\d{3})+(?![\d.]\d))\d+(?:\.\d+)+\b",
        lambda m: " nokta ".join(_cardinal(part) for part in m.group(0).split(".")),
        text,
    )
    # Integers and decimals, with optional "." thousands separators
    return re.sub(r"\b(?:\d{1,3}(?:\.\d{3})+|\d+)(?:,\d+)?\b", _replace_number, text)


def _load_acronyms() -> dict:
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    acronyms = _load_acronyms_from_json(os.path.join(project_root, "acronyms.json"))
    return acronyms or _load_acronyms_from_url(ACRONYMS_URL)


def clean_text(text: str, normalize: bool = True) -> str:
    """Normalize text into a TTS-friendly form, one paragraph per line.

    Paragraphs are separated by blank lines in the input. Single line breaks are
    treated as line wrapping.
    """
    if not text:
        return ""

    text = unicodedata.normalize("NFC", text).replace("\r\n", "\n").replace("\r", "\n")
    text = text.replace("\u00ad", "")
    # Re-join words hyphenated across a line break: "kita-\nbın" -> "kitabın"
    text = re.sub(r"(?<=[^\W\d_])-[ \t]*\n[ \t]*(?=[a-zçğıöşü])", "", text)
    text = re.sub(r"https?://\S+", "", text)
    acronyms = _load_acronyms() if normalize else {}

    paragraphs = []
    for paragraph in re.split(r"\n\s*\n", text):
        paragraph = re.sub(r"\s+", " ", paragraph)
        if normalize:
            paragraph = expand_acronyms(paragraph, acronyms)
            paragraph = convert_numbers_to_words(paragraph)
            paragraph = re.sub(r"\s+([,.;:!?])", r"\1", paragraph)
            paragraph = re.sub(r"([.?!])(?=[^\W\d_])", r"\1 ", paragraph)
        paragraph = re.sub(r"[^\w\s.,!?;:'\"’\-–—()]", " ", paragraph)
        paragraph = re.sub(r"\s+", " ", paragraph).strip()
        if paragraph:
            paragraphs.append(paragraph)

    return "\n".join(paragraphs)


def chunk_text(text: str, max_chars: int = 500) -> list[str]:
    """Split article text into readable chunks for synthesis."""
    if not text:
        return []

    paragraphs = [p.strip() for p in re.split(r"\n+", text) if p.strip()]
    chunks: list[str] = []

    for paragraph in paragraphs:
        sentences = nltk.sent_tokenize(paragraph, language="turkish")
        current = ""

        for sentence in sentences:
            if len(current) + len(sentence) + 1 <= max_chars:
                current = (current + " " + sentence).strip() if current else sentence.strip()
            elif sentence.strip():
                if current:
                    chunks.append(current)
                if len(sentence) > max_chars:
                    words = sentence.split()
                    current = ""
                    for word in words:
                        if len(current) + len(word) + 1 <= max_chars:
                            current = (current + " " + word).strip() if current else word.strip()
                        else:
                            if current:
                                chunks.append(current)
                            current = word
                    if current:
                        chunks.append(current)
                    current = ""
                else:
                    chunks.append(sentence.strip())
                    current = ""

        if current:
            chunks.append(current)

    return [chunk for chunk in chunks if chunk]
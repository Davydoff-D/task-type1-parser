"""
OCR utilities: initialization, text recognition, character correction.
"""

import re
import string
from typing import Optional, Tuple

import cv2
import numpy as np

# Lazy-loaded EasyOCR readers
_reader = None
_reader_ru = None

# ── Alphabet constants ─────────────────────────────────────────────────

CYRILLIC_UPPERCASE = "АБВГДЕЖЗИКЛМНОПРСТУФХЦЧШЩЭЮЯ"

# Ordered Cyrillic alphabet (like string.ascii_uppercase for Latin)
CYRILLIC_ORDERED = list(CYRILLIC_UPPERCASE)


def is_latin_label(label: str) -> bool:
    """Check if label is a single Latin uppercase letter."""
    return len(label) == 1 and label in string.ascii_uppercase


def is_cyrillic_label(label: str) -> bool:
    """Check if label is a single Cyrillic uppercase letter."""
    return len(label) == 1 and label in CYRILLIC_UPPERCASE


def is_valid_vertex_label(label: str) -> bool:
    """Check if label is a valid vertex label (Latin or Cyrillic uppercase)."""
    return is_latin_label(label) or is_cyrillic_label(label)


def detect_alphabet(labels: set[str]) -> str:
    """Detect whether a set of labels uses Latin or Cyrillic alphabet.
    Returns 'latin', 'cyrillic', or 'latin' (default).
    """
    lat_count = sum(1 for l in labels if is_latin_label(l))
    cyr_count = sum(1 for l in labels if is_cyrillic_label(l))
    # Some letters are shared (A, B, C, E, H, K, M, O, P, T, X)
    # Count pure-cyrillic letters (no Latin equivalent shape)
    pure_cyr = sum(1 for l in labels if l in "БГДЖЗИЛФЦЧШЩЭЮЯ")
    if pure_cyr > 0 or cyr_count > lat_count:
        return "cyrillic"
    return "latin"


def get_alphabet_chars(alphabet: str) -> str:
    """Get the character set for the given alphabet."""
    if alphabet == "cyrillic":
        return CYRILLIC_UPPERCASE
    return string.ascii_uppercase


def get_ordered_alphabet(alphabet: str) -> list[str]:
    """Get ordered list of characters for the given alphabet."""
    if alphabet == "cyrillic":
        return CYRILLIC_ORDERED
    return list(string.ascii_uppercase)


def expected_label_set(n: int, alphabet: str) -> set[str]:
    """Return the first N labels from the given alphabet."""
    ordered = get_ordered_alphabet(alphabet)
    return set(ordered[:n])


def label_ord(label: str) -> int:
    """Return ordinal position of label in its alphabet (0-based)."""
    if label in CYRILLIC_UPPERCASE:
        return CYRILLIC_UPPERCASE.index(label)
    if label in string.ascii_uppercase:
        return ord(label) - ord("A")
    return -1


def label_from_ord(idx: int, alphabet: str) -> str:
    """Return label at ordinal position idx in the given alphabet."""
    ordered = get_ordered_alphabet(alphabet)
    if 0 <= idx < len(ordered):
        return ordered[idx]
    return "?"


def get_reader(langs: list[str] | None = None):
    """Get or create a shared EasyOCR reader (singleton)."""
    global _reader
    if _reader is None:
        import easyocr
        _reader = easyocr.Reader(langs or ["en"], gpu=False)
    return _reader


def get_reader_ru():
    """Get or create a shared EasyOCR reader with Russian + English."""
    global _reader_ru
    if _reader_ru is None:
        import easyocr
        _reader_ru = easyocr.Reader(["ru", "en"], gpu=False)
    return _reader_ru


# ── Character correction maps ──────────────────────────────────────────

# Common OCR mistakes when reading digits
_DIGIT_CORRECTIONS = {
    "O": "0", "o": "0",
    "I": "1", "l": "1", "|": "1",
    "S": "5", "s": "5",
    "B": "8",
    "Z": "2", "z": "2",
    "G": "6",
    "q": "9",
    "D": "0",
}

# Common OCR mistakes when reading uppercase Latin letters
_LETTER_CORRECTIONS = {
    "0": "O",
    "1": "I",
    "8": "B",
    "5": "S",
    "6": "G",
}


def correct_to_digit(text: str) -> str:
    """Attempt to correct OCR text into a digit string."""
    result = []
    for ch in text.strip():
        if ch.isdigit():
            result.append(ch)
        elif ch in _DIGIT_CORRECTIONS:
            result.append(_DIGIT_CORRECTIONS[ch])
        # Skip other characters (noise)
    return "".join(result)


def correct_to_letter(text: str) -> str:
    """Attempt to correct OCR text into an uppercase Latin letter."""
    text = text.strip().upper()
    if len(text) == 1 and text in string.ascii_uppercase:
        return text
    # Try correction
    for ch in text:
        corrected = _LETTER_CORRECTIONS.get(ch, ch).upper()
        if corrected in string.ascii_uppercase:
            return corrected
    return text


def correct_to_cyrillic_letter(text: str) -> str:
    """Attempt to correct OCR text into an uppercase Cyrillic letter."""
    text = text.strip().upper()
    if len(text) == 1 and text in CYRILLIC_UPPERCASE:
        return text
    # Single-char that looks like Cyrillic
    for ch in text:
        ch = ch.upper()
        if ch in CYRILLIC_UPPERCASE:
            return ch
    return text


def parse_int(text: str) -> Optional[int]:
    """Try to parse OCR text as an integer, with correction."""
    corrected = correct_to_digit(text)
    if corrected:
        try:
            return int(corrected)
        except ValueError:
            return None
    return None


# ── Image preprocessing helpers ─────────────────────────────────────────

def preprocess_for_ocr(
    img: np.ndarray,
    invert: bool = True,
    blur_ksize: int = 1,
) -> np.ndarray:
    """Convert image to clean binary for OCR."""
    if len(img.shape) == 3:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    else:
        gray = img.copy()

    if blur_ksize > 1:
        gray = cv2.GaussianBlur(gray, (blur_ksize, blur_ksize), 0)

    # Otsu threshold
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    if invert:
        # Make text white on black (EasyOCR prefers dark-on-light, but
        # we may invert depending on the situation)
        mean_val = np.mean(binary)
        if mean_val < 127:
            binary = cv2.bitwise_not(binary)

    return binary


def parse_label(text: str) -> int | str:
    """Parse a label like 'П1', '1', 'P2', etc.
    
    Returns int if it's a pure number, string otherwise.
    Normalizes Cyrillic П/п and Latin P/p prefixes.
    """
    text = text.strip()
    if not text:
        return text
    
    # Pure number
    try:
        return int(text)
    except ValueError:
        pass
    
    # Try to extract number after a letter prefix (П1, P2, etc.)
    match = re.match(r'^[ПпPp]\s*(\d+)$', text)
    if match:
        return f"П{match.group(1)}"
    
    # Correct OCR artifacts: "Пб" → "П6", "ПЗ" → "П3"
    # Cyrillic б looks like 6, З looks like 3
    _cyrillic_digit_map = {
        'б': '6', 'Б': '6',
        'З': '3', 'з': '3',
        'О': '0', 'о': '0',
    }
    if len(text) >= 2 and text[0] in 'ПпPp':
        rest = text[1:]
        corrected = ''.join(_cyrillic_digit_map.get(c, c) for c in rest)
        try:
            num = int(corrected)
            return f"П{num}"
        except ValueError:
            pass
    
    return text


def ocr_label_cell(
    img: np.ndarray,
    min_confidence: float = 0.1,
) -> tuple[int | str | None, float]:
    """OCR a label cell that may contain text like 'П1', '1', 'Номер пункта', etc.
    
    Uses Russian+English reader. Returns (parsed_label, confidence).
    """
    reader = get_reader_ru()
    
    # Check if cell has enough content
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if len(img.shape) == 3 else img
    _, cell_bin = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    dark_ratio = np.sum(cell_bin > 0) / cell_bin.size
    if dark_ratio < 0.01:
        return None, 0.0
    
    # Upscale
    ch, cw = img.shape[:2]
    scale = max(60 / ch, 60 / cw, 3.0)
    img_up = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    
    # Add white border
    border = 15
    img_up = cv2.copyMakeBorder(
        img_up, border, border, border, border,
        cv2.BORDER_CONSTANT, value=(255, 255, 255)
    )
    
    results = reader.readtext(img_up, paragraph=False, min_size=3)
    
    if not results:
        return None, 0.0
    
    # Get best result
    results.sort(key=lambda r: r[2], reverse=True)
    text = results[0][1].strip()
    conf = float(results[0][2])
    
    if conf < min_confidence:
        return None, 0.0
    
    label = parse_label(text)
    return label, conf


def ocr_region(
    img: np.ndarray,
    allowlist: str | None = None,
    min_confidence: float = 0.2,
) -> list[Tuple[str, float]]:
    """
    Run OCR on an image region.
    Returns list of (text, confidence) pairs.
    """
    reader = get_reader()
    results = reader.readtext(
        img,
        allowlist=allowlist,
        paragraph=False,
        min_size=5,
        text_threshold=0.4,
        low_text=0.3,
    )
    out = []
    for bbox, text, conf in results:
        if conf >= min_confidence and text.strip():
            out.append((text.strip(), float(conf)))
    return out


def ocr_single_value(
    img: np.ndarray,
    allowlist: str | None = None,
    min_confidence: float = 0.2,
) -> Tuple[Optional[str], float]:
    """
    Run OCR and return the single best result.
    Returns (text, confidence) or (None, 0.0).
    """
    results = ocr_region(img, allowlist=allowlist, min_confidence=min_confidence)
    if not results:
        return None, 0.0
    # Return highest confidence result
    results.sort(key=lambda x: x[1], reverse=True)
    return results[0]

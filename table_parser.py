"""
Table parser: detects table grid, extracts cell values via OCR.

Pipeline:
1. Preprocess image → grayscale + binary
2. Detect horizontal & vertical lines via morphology
3. Find grid intersections → build cell coordinates
4. OCR each cell + row/column headers
5. Return structured table data
"""

from dataclasses import dataclass, field
from typing import Optional

import cv2
import numpy as np

from ocr_utils import (
    get_reader,
    get_reader_ru,
    ocr_single_value,
    parse_int,
    preprocess_for_ocr,
    correct_to_digit,
    ocr_label_cell,
    parse_label,
)


@dataclass
class TableCell:
    row: int | str
    col: int | str
    value: int | str
    confidence: float = 1.0


@dataclass
class TableResult:
    row_labels: list[int | str] = field(default_factory=list)
    col_labels: list[int | str] = field(default_factory=list)
    cells: list[TableCell] = field(default_factory=list)
    is_symmetric_hint: bool = False
    avg_confidence: float = 0.0
    warnings: list[str] = field(default_factory=list)
    # Debug info
    grid_image: Optional[np.ndarray] = None
    cell_rects: list = field(default_factory=list)


def _normalize_label_list(labels: list) -> list:
    """Normalize a list of labels so that bare integers are converted to 'Пn'
    format when the majority of labels already follow that pattern.

    Example: ['П1', 'П2', ..., 'П6', 7] → ['П1', 'П2', ..., 'П6', 'П7']
    """
    import re as _re

    if not labels:
        return labels

    # Count how many labels match 'Пn' pattern
    prefixed_count = sum(
        1 for lbl in labels
        if isinstance(lbl, str) and _re.match(r'^П\d+$', lbl)
    )

    # If majority (≥50%) follow 'Пn' pattern, convert bare integers
    if prefixed_count >= len(labels) / 2:
        return [
            f"П{lbl}" if isinstance(lbl, int) else lbl
            for lbl in labels
        ]

    return labels


def _validate_and_fix_labels(labels: list) -> list:
    """Validate that labels form a sensible sequence.

    Accepted forms:
      - sequential integers 1..N
      - 'Пn' with n = 1..N
    If labels are none of the above (e.g. OCR misreads like [21, 2, 3, 4, 16, 13, 7]),
    fall back to plain sequential 1..N.
    """
    import re as _re

    if not labels:
        return labels

    n = len(labels)

    # Check: already sequential ints 1..N?
    if labels == list(range(1, n + 1)):
        return labels

    # Check: all 'Пk' with k = 1..N?
    if all(isinstance(lbl, str) and _re.match(r'^П\d+$', lbl) for lbl in labels):
        nums = [int(_re.search(r'\d+', lbl).group()) for lbl in labels]
        if nums == list(range(1, n + 1)):
            return labels

    # Otherwise, check if there are int labels that look wrong.
    # If all labels are ints, check if they are sequential.
    int_labels = [lbl for lbl in labels if isinstance(lbl, int)]
    if len(int_labels) == n:
        # All ints — if not sequential 1..N, replace with 1..N
        if sorted(int_labels) != list(range(1, n + 1)):
            return list(range(1, n + 1))
        return labels

    # Mixed or string labels that passed normalize — keep as-is
    return labels


def _detect_lines(binary: np.ndarray, horizontal: bool, min_length_ratio: float = 0.15):
    """Detect horizontal or vertical lines using morphological operations."""
    h, w = binary.shape[:2]

    if horizontal:
        min_length = int(w * min_length_ratio)
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (min_length, 1))
    else:
        min_length = int(h * min_length_ratio)
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, min_length))

    # Erode then dilate to isolate lines
    detected = cv2.erode(binary, kernel, iterations=1)
    detected = cv2.dilate(detected, kernel, iterations=1)

    return detected


def _find_line_positions(line_img: np.ndarray, axis: int, min_gap: int = 10) -> list[int]:
    """
    Find positions of lines along an axis.
    axis=0 → horizontal lines (find y-positions)
    axis=1 → vertical lines (find x-positions)
    """
    # Project onto the axis
    if axis == 0:
        projection = np.sum(line_img, axis=1)
    else:
        projection = np.sum(line_img, axis=0)

    projection = (projection > 0).astype(np.uint8)

    # Find contiguous regions
    positions = []
    in_region = False
    start = 0

    for i, val in enumerate(projection):
        if val > 0 and not in_region:
            in_region = True
            start = i
        elif val == 0 and in_region:
            in_region = False
            mid = (start + i) // 2
            if not positions or (mid - positions[-1]) >= min_gap:
                positions.append(mid)

    if in_region:
        mid = (start + len(projection)) // 2
        if not positions or (mid - positions[-1]) >= min_gap:
            positions.append(mid)

    return sorted(positions)


def _find_table_region(img: np.ndarray) -> tuple[int, int, int, int]:
    """
    Find the bounding box of the table in the image.
    Uses multiple strategies: grid intersections, line bounding boxes, vertical density.
    Returns (x, y, w, h).
    """
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if len(img.shape) == 3 else img.copy()
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    h_img, w_img = binary.shape[:2]

    # Detect horizontal and vertical lines
    h_lines = _detect_lines(binary, horizontal=True, min_length_ratio=0.08)
    v_lines = _detect_lines(binary, horizontal=False, min_length_ratio=0.08)

    # Strategy 1: Find intersections of horizontal & vertical lines
    intersections = cv2.bitwise_and(h_lines, v_lines)
    n_intersection_pixels = np.sum(intersections > 0)

    if n_intersection_pixels > 20:
        # Dilate intersections to form clusters
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15))
        dilated = cv2.dilate(intersections, kernel, iterations=3)
        contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        if contours:
            rects = [cv2.boundingRect(c) for c in contours]
            best_rect = max(rects, key=lambda r: r[2] * r[3])
            x, y, w, h = best_rect

            # If the single largest contour is too narrow (aspect < 0.2)
            # but there are multiple contours aligned vertically, they
            # might be separate columns of the same grid (e.g. download28).
            # Combine them.
            aspect = min(w, h) / max(w, h) if max(w, h) > 0 else 0
            if aspect < 0.2 and len(rects) > 1:
                # Group contours by overlapping y-range with the tallest
                rects_sorted = sorted(rects, key=lambda r: r[3], reverse=True)
                tallest = rects_sorted[0]
                ty0, ty1 = tallest[1], tallest[1] + tallest[3]
                aligned = [r for r in rects
                           if r[1] < ty1 and r[1] + r[3] > ty0]
                if len(aligned) >= 3:
                    all_pts = []
                    for (rx, ry, rw, rh) in aligned:
                        all_pts.append([rx, ry])
                        all_pts.append([rx + rw, ry + rh])
                    x, y, w, h = cv2.boundingRect(np.array(all_pts))

            # Sanity check: the region should be at least 5% of image
            if w * h > 0.05 * w_img * h_img:
                pad = 10
                x = max(0, x - pad)
                y = max(0, y - pad)
                w = min(w_img - x, w + 2 * pad)
                h = min(h_img - y, h + 2 * pad)
                return x, y, w, h

    # Strategy 2: Use combined line contours but exclude full-image bounding box
    combined = cv2.bitwise_or(h_lines, v_lines)
    contours, _ = cv2.findContours(combined, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    candidates = []
    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)
        area = w * h
        # Skip contours that cover almost the entire image (frame/border)
        if w > w_img * 0.9 and h > h_img * 0.9:
            continue
        if w > w_img * 0.1 and h > h_img * 0.1:
            candidates.append((x, y, w, h, area))

    if candidates:
        best = max(candidates, key=lambda c: c[4])
        x, y, w, h = best[:4]
        pad = 5
        x = max(0, x - pad)
        y = max(0, y - pad)
        w = min(w_img - x, w + 2 * pad)
        h = min(h_img - y, h + 2 * pad)
        return x, y, w, h

    # Strategy 3: Vertical line density analysis
    v_proj = np.sum(v_lines > 0, axis=0)
    threshold = h_img * 0.1
    table_end = w_img // 2
    for x in range(w_img - 1, 0, -1):
        if v_proj[x] > threshold:
            table_end = x + 10
            break

    return 0, 0, min(table_end, w_img), h_img


def _refine_positions(positions: list[int], line_img: np.ndarray, axis: int,
                      min_gap: int = 10) -> list[int]:
    """Post-process detected line positions to fix cases where a grid line
    is merged with adjacent cell content, causing the position to drift.

    For each gap that is significantly wider than the median, scan the line
    detection image for a strong line within that gap and insert it.
    """
    if len(positions) < 3:
        return positions

    gaps = [positions[i + 1] - positions[i] for i in range(len(positions) - 1)]
    median_gap = float(sorted(gaps)[len(gaps) // 2])
    if median_gap < 5:
        return positions

    # Project onto axis
    if axis == 0:
        projection = np.sum(line_img, axis=1)
    else:
        projection = np.sum(line_img, axis=0)

    # Threshold for a "strong" line — at least 40% of the other dimension
    strong_thresh = (line_img.shape[1 - axis]) * 0.4 * 255

    new_positions = [positions[0]]
    for i, gap in enumerate(gaps):
        if gap > median_gap * 1.4:
            # Look for a strong line in this gap
            start = positions[i] + min_gap
            end = positions[i + 1] - min_gap
            best_y = None
            best_val = 0
            for pos in range(start, end):
                if pos < len(projection) and projection[pos] > strong_thresh:
                    if projection[pos] > best_val:
                        best_val = projection[pos]
                        best_y = pos
            if best_y is not None:
                new_positions.append(best_y)
        new_positions.append(positions[i + 1])

    return sorted(set(new_positions))


def _extract_grid(table_img: np.ndarray, min_gap: int = 10):
    """
    Extract grid line positions from the table image.
    Returns (row_positions, col_positions) — lists of y and x coordinates.
    """
    gray = cv2.cvtColor(table_img, cv2.COLOR_BGR2GRAY) if len(table_img.shape) == 3 else table_img
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    h_lines = _detect_lines(binary, horizontal=True, min_length_ratio=0.15)
    v_lines = _detect_lines(binary, horizontal=False, min_length_ratio=0.15)

    h_pos = _find_line_positions(h_lines, axis=0, min_gap=min_gap)
    v_pos = _find_line_positions(v_lines, axis=1, min_gap=min_gap)

    # Refine: split wide rows/cols where a hidden grid line was merged
    h_pos = _refine_positions(h_pos, h_lines, axis=0, min_gap=min_gap)
    v_pos = _refine_positions(v_pos, v_lines, axis=1, min_gap=min_gap)

    return h_pos, v_pos


def _ocr_cell(table_img: np.ndarray, y1: int, y2: int, x1: int, x2: int) -> tuple[Optional[int | str], float]:
    """OCR a single cell region and try to extract an integer.
    Returns special value '*' for asterisk cells."""
    pad = 2
    h, w = table_img.shape[:2]
    y1c = max(0, y1 + pad)
    y2c = min(h, y2 - pad)
    x1c = max(0, x1 + pad)
    x2c = min(w, x2 - pad)

    if y2c - y1c < 3 or x2c - x1c < 3:
        return None, 0.0

    cell_img = table_img[y1c:y2c, x1c:x2c]

    # Convert to grayscale for emptiness check
    gray_cell = cv2.cvtColor(cell_img, cv2.COLOR_BGR2GRAY) if len(cell_img.shape) == 3 else cell_img

    # Check if cell has enough dark pixels (text)
    _, cell_bin = cv2.threshold(gray_cell, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    dark_ratio = np.sum(cell_bin > 0) / cell_bin.size
    if dark_ratio < 0.01:
        return None, 0.0

    # Always upscale for reliable OCR — target at least 60px height
    ch, cw = cell_img.shape[:2]
    scale = max(60 / ch, 60 / cw, 3.0)
    cell_up = cv2.resize(cell_img, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)

    # Add white border around the cell for better OCR
    border = 15
    cell_up = cv2.copyMakeBorder(
        cell_up, border, border, border, border,
        cv2.BORDER_CONSTANT, value=(255, 255, 255)
    )

    # First try with digits-only allowlist
    text, conf = ocr_single_value(cell_up, allowlist="0123456789", min_confidence=0.1)

    if text is not None:
        value = parse_int(text)
        if value is not None:
            return value, conf

    # If digit OCR failed, try with broader allowlist to detect asterisks
    text2, conf2 = ocr_single_value(cell_up, allowlist="0123456789*", min_confidence=0.1)
    if text2 is not None and '*' in text2:
        return '*', conf2

    # Check for asterisk/star by analyzing shape: asterisk has high dark ratio
    # but no recognized digits, with characteristic pattern
    if dark_ratio > 0.03 and text is None:
        # Heavily filled cell (e.g. diagonal in * tables) → treat as *
        if dark_ratio > 0.8:
            return '*', 0.95

        # Try full OCR to see if it's an asterisk
        from ocr_utils import get_reader_ru
        reader = get_reader_ru()
        results = reader.readtext(cell_up, paragraph=False, min_size=3)
        for bbox, rtxt, rconf in results:
            rtxt = rtxt.strip()
            if '*' in rtxt or rtxt in ('*', '×', 'x', 'X', '+'):
                return '*', float(rconf)
            # Also try to parse as number with full OCR
            val = parse_int(rtxt)
            if val is not None:
                return val, float(rconf)

        # Contour-based detection: a small isolated contour in a cell that
        # OCR can't read is very likely a * or similar symbol.
        contours, _ = cv2.findContours(
            cell_bin, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE
        )
        meaningful = [c for c in contours if cv2.contourArea(c) >= 4]
        if 1 <= len(meaningful) <= 3:
            max_area = max(cv2.contourArea(c) for c in meaningful)
            if max_area < cell_bin.size * 0.5:
                return '*', 0.80

    if text is not None:
        value = parse_int(text)
        return value, conf

    return None, 0.0


def _detect_header_offset(table_img: np.ndarray, h_pos: list[int], v_pos: list[int]) -> tuple[int, int]:
    """Detect which row contains column labels and which column contains row labels.
    
    Some tables have a merged header row (e.g., 'Номер пункта') before the actual
    label row. This function detects the correct offsets.
    
    When labels (П1..Пn) are placed *outside* the grid (above / to the left),
    returns (-1, -1) so parse_table reads all grid cells as data and takes
    labels from the external strips.
    
    Returns (header_row_idx, header_col_idx) — the grid row/col containing labels,
    or -1 when labels are external.
    """
    n_rows = len(h_pos) - 1
    n_cols = len(v_pos) - 1

    # ── Check for external labels (outside the grid) ────────────────
    # If there is a strip to the left of the first vertical line that
    # contains sequential Пn labels, then there is no header column
    # inside the grid.
    external_row_labels = _try_read_external_labels_col(
        table_img, h_pos, v_pos
    )
    external_col_labels = _try_read_external_labels_row(
        table_img, h_pos, v_pos
    )
    if external_row_labels is not None or external_col_labels is not None:
        return -1, -1
    
    best_row = 0
    best_col = 0
    
    # Check first few rows for valid labels
    for ri in range(min(3, n_rows)):
        valid_count = 0
        for ci in range(1, min(n_cols, 5)):
            y1, y2 = h_pos[ri], h_pos[ri + 1]
            x1, x2 = v_pos[ci], v_pos[ci + 1]
            cell_img = table_img[y1:y2, x1:x2]
            if cell_img.shape[0] < 3 or cell_img.shape[1] < 3:
                continue
            label, conf = ocr_label_cell(cell_img)
            if label is not None and conf > 0.3:
                lstr = str(label)
                # Check if it looks like a label (П1, П2, or 1, 2, etc.)
                if (lstr.startswith('П') and len(lstr) <= 4) or lstr.isdigit():
                    valid_count += 1
        if valid_count >= 2:
            best_row = ri
            break
    
    # Check first few columns for valid labels
    for ci in range(min(3, n_cols)):
        valid_count = 0
        for ri in range(best_row + 1, min(n_rows, best_row + 5)):
            y1, y2 = h_pos[ri], h_pos[ri + 1]
            x1, x2 = v_pos[ci], v_pos[ci + 1]
            cell_img = table_img[y1:y2, x1:x2]
            if cell_img.shape[0] < 3 or cell_img.shape[1] < 3:
                continue
            label, conf = ocr_label_cell(cell_img)
            if label is not None and conf > 0.3:
                lstr = str(label)
                if (lstr.startswith('П') and len(lstr) <= 4) or lstr.isdigit():
                    valid_count += 1
        if valid_count >= 2:
            best_col = ci
            break
    
    # ── Squareness check ──────────────────────────────────────────────
    # Adjacency matrices are always NxN.  If the current header offsets
    # give a non-square data region, try all reasonable combinations
    # (including "no header column") and pick the best square.
    # Prefer configs where the header row contains recognizable labels.
    data_rows = n_rows - (best_row + 1)
    data_cols = n_cols - (best_col + 1)

    if data_rows != data_cols and data_rows >= 2 and data_cols >= 2:
        best_score = -1
        best_config = None

        def _count_valid_labels_in_row(ri: int, col_start: int) -> int:
            count = 0
            for ci in range(col_start, min(n_cols, col_start + 8)):
                y1, y2 = h_pos[ri], h_pos[ri + 1]
                x1, x2 = v_pos[ci], v_pos[ci + 1]
                cell_img = table_img[y1:y2, x1:x2]
                if cell_img.shape[0] < 3 or cell_img.shape[1] < 3:
                    continue
                lbl, c = ocr_label_cell(cell_img)
                if lbl is not None and c > 0.3:
                    ls = str(lbl)
                    if (ls.startswith('П') and len(ls) <= 4) or ls.isdigit():
                        count += 1
            return count

        for try_row in range(min(4, n_rows - 1)):
            # Try with various header columns
            for try_col in range(min(4, n_cols - 1)):
                dr = n_rows - (try_row + 1)
                dc = n_cols - (try_col + 1)
                if dr == dc and dr >= 2:
                    nlabels = _count_valid_labels_in_row(try_row, try_col + 1)
                    score = nlabels * 100 + dr
                    if score > best_score:
                        best_score = score
                        best_config = (try_row, try_col)

            # Also try WITHOUT header column (all columns are data)
            dr = n_rows - (try_row + 1)
            dc = n_cols  # no column removed
            if dr == dc and dr >= 2:
                nlabels = _count_valid_labels_in_row(try_row, 0)
                score = nlabels * 100 + dr
                if score > best_score:
                    best_score = score
                    best_config = (try_row, -1)

        if best_config:
            best_row, best_col = best_config

    return best_row, best_col


def _try_read_external_labels_col(
    table_img: np.ndarray,
    h_pos: list[int],
    v_pos: list[int],
) -> list[str] | None:
    """Try to read row labels from the strip LEFT of the grid.

    Returns a list of labels (len == n_rows) if successful, else None.
    """
    left_margin = v_pos[0]
    if left_margin < 8:
        return None  # No meaningful space to the left
    n_rows = len(h_pos) - 1
    left_strip = table_img[h_pos[0]:h_pos[-1], 0:left_margin]
    if left_strip.shape[0] < 5 or left_strip.shape[1] < 5:
        return None

    reader = get_reader_ru()
    scale = max(6.0, 60.0 / left_strip.shape[1])
    up = cv2.resize(left_strip, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    border = 15
    up = cv2.copyMakeBorder(up, border, border, border, border,
                            cv2.BORDER_CONSTANT, value=(255, 255, 255))
    try:
        results = reader.readtext(up, paragraph=False, min_size=1,
                                  text_threshold=0.05, low_text=0.05)
    except Exception:
        return None
    # Parse results into labels
    import re as _re
    labels = []
    for bbox, text, conf in results:
        text = text.strip()
        parsed = parse_label(text)
        pstr = str(parsed)
        if _re.match(r'^П\d+$', pstr):
            labels.append(pstr)

    if len(labels) >= n_rows * 0.7:
        # Good enough — pad to n_rows if needed
        return labels[:n_rows] if len(labels) >= n_rows else None
    return None


def _try_read_external_labels_row(
    table_img: np.ndarray,
    h_pos: list[int],
    v_pos: list[int],
) -> list[str] | None:
    """Try to read column labels from the strip ABOVE the grid.

    Returns a list of labels (len == n_cols) if successful, else None.
    """
    top_margin = h_pos[0]
    if top_margin < 8:
        return None
    n_cols = len(v_pos) - 1
    top_strip = table_img[0:top_margin, v_pos[0]:v_pos[-1]]
    if top_strip.shape[0] < 5 or top_strip.shape[1] < 5:
        return None

    reader = get_reader_ru()
    scale = max(6.0, 60.0 / top_strip.shape[0])
    up = cv2.resize(top_strip, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    border = 15
    up = cv2.copyMakeBorder(up, border, border, border, border,
                            cv2.BORDER_CONSTANT, value=(255, 255, 255))
    try:
        results = reader.readtext(up, paragraph=False, min_size=1,
                                  text_threshold=0.05, low_text=0.05)
    except Exception:
        return None
    import re as _re
    labels = []
    for bbox, text, conf in results:
        text = text.strip()
        parsed = parse_label(text)
        pstr = str(parsed)
        if _re.match(r'^П\d+$', pstr):
            labels.append(pstr)

    if len(labels) >= n_cols * 0.7:
        return labels[:n_cols] if len(labels) >= n_cols else None
    return None


def parse_table(img: np.ndarray) -> TableResult:
    """
    Main entry point: detect and parse the table from the image.
    """
    result = TableResult()

    # 1. Find table region
    tx, ty, tw, th = _find_table_region(img)
    table_img = img[ty:ty + th, tx:tx + tw]

    # 2. Extract grid
    h_pos, v_pos = _extract_grid(table_img)

    if len(h_pos) < 3 or len(v_pos) < 3:
        result.warnings.append(
            f"Grid detection found too few lines: {len(h_pos)} horizontal, {len(v_pos)} vertical"
        )
        # Try with relaxed parameters
        h_pos, v_pos = _extract_grid(table_img, min_gap=5)

    if len(h_pos) < 3 or len(v_pos) < 3:
        result.warnings.append("Failed to detect table grid")
        return result

    n_rows = len(h_pos) - 1
    n_cols = len(v_pos) - 1

    # 3. Auto-detect header row and column offsets
    header_row, header_col = _detect_header_offset(table_img, h_pos, v_pos)

    if header_row == -1:
        # Labels are external (outside the grid) — all grid cells are data.
        data_row_start = 0
        data_col_start = 0

        # Try to read external labels; fall back to sequential 1..N.
        ext_row = _try_read_external_labels_col(table_img, h_pos, v_pos)
        ext_col = _try_read_external_labels_row(table_img, h_pos, v_pos)

        # For a symmetric adjacency matrix, row and col labels are the same.
        # If only one side was read successfully, use it for both.
        if ext_row is not None and ext_col is None:
            ext_col = ext_row
        elif ext_col is not None and ext_row is None:
            ext_row = ext_col

        row_labels = ext_row if ext_row is not None else list(range(1, n_rows + 1))
        col_labels = ext_col if ext_col is not None else list(range(1, n_cols + 1))
    else:
        data_row_start = header_row + 1
        data_col_start = max(header_col + 1, 0)  # -1 means no header column

        # 4. Read column labels from the header row
        col_labels = []
        for j in range(data_col_start, n_cols):
            y1, y2 = h_pos[header_row], h_pos[header_row + 1]
            x1, x2 = v_pos[j], v_pos[j + 1]
            cell_img = table_img[y1:y2, x1:x2]
            if cell_img.shape[0] < 3 or cell_img.shape[1] < 3:
                col_labels.append(j - data_col_start + 1)
                continue
            label, conf = ocr_label_cell(cell_img)
            if label is not None:
                col_labels.append(label)
            else:
                col_labels.append(j - data_col_start + 1)  # fallback

        # 5. Read row labels from the header column
        row_labels = []
        if header_col >= 0:
            for i in range(data_row_start, n_rows):
                y1, y2 = h_pos[i], h_pos[i + 1]
                x1, x2 = v_pos[header_col], v_pos[header_col + 1]
                cell_img = table_img[y1:y2, x1:x2]
                if cell_img.shape[0] < 3 or cell_img.shape[1] < 3:
                    row_labels.append(i - data_row_start + 1)
                    continue
                label, conf = ocr_label_cell(cell_img)
                if label is not None:
                    row_labels.append(label)
                else:
                    row_labels.append(i - data_row_start + 1)  # fallback
        else:
            # No header column — use sequential labels matching col_labels
            n_data = n_rows - data_row_start
            row_labels = list(range(1, n_data + 1))

    # Normalize labels: if majority follow a pattern like 'Пn', convert bare
    # integers to the same pattern (fixes OCR misreads like '7' instead of 'П7').
    row_labels = _normalize_label_list(row_labels)
    col_labels = _normalize_label_list(col_labels)

    # Validate labels: if they are not sequential (1..N or П1..Пn), OCR was
    # unreliable and we fall back to plain sequential integers.
    row_labels = _validate_and_fix_labels(row_labels)
    col_labels = _validate_and_fix_labels(col_labels)

    result.row_labels = row_labels
    result.col_labels = col_labels

    # 6. OCR each data cell (skip header rows and header columns)
    confidences = []
    cell_rects = []

    for i in range(data_row_start, n_rows):
        for j in range(data_col_start, n_cols):
            y1, y2 = h_pos[i], h_pos[i + 1]
            x1, x2 = v_pos[j], v_pos[j + 1]

            value, conf = _ocr_cell(table_img, y1, y2, x1, x2)

            ri = i - data_row_start
            ci = j - data_col_start

            cell_rects.append({
                "row_idx": i,
                "col_idx": j,
                "rect": (tx + x1, ty + y1, tx + x2, ty + y2),
                "value": value,
            })

            if value is not None:
                row_label = row_labels[ri] if ri < len(row_labels) else ri + 1
                col_label = col_labels[ci] if ci < len(col_labels) else ci + 1
                
                cell = TableCell(
                    row=row_label,
                    col=col_label,
                    value=value,
                    confidence=conf,
                )
                result.cells.append(cell)
                confidences.append(conf)

                if conf < 0.5:
                    result.warnings.append(
                        f"Low confidence ({conf:.2f}) for cell ({row_label}, {col_label}) = {value}"
                    )

    result.avg_confidence = float(np.mean(confidences)) if confidences else 0.0
    result.cell_rects = cell_rects

    # Store grid image region for debug
    result.grid_image = table_img.copy()

    return result

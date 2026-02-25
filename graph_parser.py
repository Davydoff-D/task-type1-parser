"""
Graph parser: detects vertices (labeled nodes) and edges (lines) from graph image region.

Pipeline:
1. Isolate graph region (right portion of image, or area outside the table)
2. OCR to find vertex labels (uppercase Latin letters A-Z)
3. Determine vertex center coordinates from OCR bounding boxes
4. Detect lines (edges) using HoughLinesP
5. Match line endpoints to nearest vertices
6. Build and deduplicate edge list
"""

import string
from dataclasses import dataclass, field
from typing import Optional

import cv2
import numpy as np

from ocr_utils import (
    correct_to_letter, correct_to_cyrillic_letter,
    get_reader, get_reader_ru,
    CYRILLIC_UPPERCASE, detect_alphabet, get_alphabet_chars,
    get_ordered_alphabet, expected_label_set, label_ord, label_from_ord,
    is_valid_vertex_label,
)


@dataclass
class Vertex:
    label: str
    x: int
    y: int
    confidence: float = 1.0
    # Bounding box in original image coords
    bbox: tuple = (0, 0, 0, 0)  # (x1, y1, x2, y2)


@dataclass
class GraphResult:
    vertices: list[Vertex] = field(default_factory=list)
    edges: list[tuple[str, str]] = field(default_factory=list)
    avg_vertex_confidence: float = 0.0
    avg_edge_confidence: float = 0.0
    warnings: list[str] = field(default_factory=list)
    # Debug info
    graph_region: Optional[np.ndarray] = None
    detected_lines: list = field(default_factory=list)
    region_offset: tuple[int, int] = (0, 0)


def _find_graph_region(
    img: np.ndarray,
    table_right_x: Optional[int] = None,
) -> tuple[int, int, int, int]:
    """
    Find the graph region in the image.
    If table_right_x is known, find the gap between table and graph,
    then take everything after it.
    Returns (x, y, w, h).
    """
    h, w = img.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if len(img.shape) == 3 else img

    if table_right_x is not None:
        # Scan rightward from table edge to find where graph content starts
        # Look for a gap (column of mostly white pixels) after the table
        search_start = max(0, table_right_x - 5)
        gap_start = search_start

        for x in range(search_start, min(w, table_right_x + 50)):
            col = gray[:, x]
            white_ratio = np.sum(col > 200) / len(col)
            if white_ratio > 0.9:
                gap_start = x
                break

        # Find where the gap ends (graph content begins)
        gx = gap_start
        for x in range(gap_start, min(w, gap_start + 80)):
            col = gray[:, x]
            white_ratio = np.sum(col > 200) / len(col)
            if white_ratio > 0.9:
                gx = x + 1
            else:
                break

        # Ensure we don't overlap with the table grid
        gx = max(gx, table_right_x + 2)

        # Add generous left padding so vertex labels right at the edge are not
        # clipped.  Graph content (especially faint labels near the table)
        # may start well before the first "non-white" column because thin
        # lines and small text don't make a whole column dark enough.
        # Pad by ~10 % of image width but don't go back into the table.
        pad = max(30, int(w * 0.10))
        gx = max(table_right_x + 2, gx - pad)

        return gx, 0, w - gx, h

    # Heuristic: split image roughly in half, take right portion
    mid_x = w // 2
    return mid_x, 0, w - mid_x, h


def _detect_dots(graph_img: np.ndarray, offset_x: int = 0, offset_y: int = 0,
                  min_area: int = 10, max_area: int = 400,
                  min_circularity: float = 0.30) -> list[tuple[int, int, float]]:
    """Detect small filled dots/circles using contour analysis.
    
    Returns list of (x, y, radius) in original image coordinates.
    """
    gray = cv2.cvtColor(graph_img, cv2.COLOR_BGR2GRAY) if len(graph_img.shape) == 3 else graph_img
    _, bw = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    
    contours, _ = cv2.findContours(bw, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    
    dots = []
    for c in contours:
        area = cv2.contourArea(c)
        if min_area < area < max_area:
            (cx, cy), radius = cv2.minEnclosingCircle(c)
            circularity = area / (np.pi * radius * radius) if radius > 0 else 0
            if circularity >= min_circularity:
                dots.append((int(cx) + offset_x, int(cy) + offset_y, float(radius)))
    
    # Remove duplicates (dots very close to each other)
    filtered = []
    for d in sorted(dots, key=lambda x: -x[2]):  # larger dots first
        too_close = False
        for fd in filtered:
            dist = np.sqrt((d[0] - fd[0])**2 + (d[1] - fd[1])**2)
            if dist < 10:
                too_close = True
                break
        if not too_close:
            filtered.append(d)
    
    return filtered


def _has_complex_background(graph_img: np.ndarray) -> bool:
    """Check if the graph region has a complex background (e.g., pumpkin image).
    
    A complex background has significantly more dark pixels than just
    text labels and thin edge lines.
    """
    gray = cv2.cvtColor(graph_img, cv2.COLOR_BGR2GRAY) if len(graph_img.shape) == 3 else graph_img
    _, bw = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    dark_ratio = np.sum(bw > 0) / bw.size
    
    # Also check for large contours (background shapes)
    contours, _ = cv2.findContours(bw, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    large_contour_area = sum(cv2.contourArea(c) for c in contours if cv2.contourArea(c) > 500)
    large_ratio = large_contour_area / bw.size
    
    return dark_ratio > 0.04 or large_ratio > 0.2


def _detect_vertex_blobs(
    graph_img: np.ndarray,
    offset_x: int,
    offset_y: int,
    existing_vertices: list['Vertex'],
    min_area: int = 8,
    max_area: int = 800,
) -> list[tuple[int, int, float]]:
    """Detect dark blobs that are likely vertex markers but weren't found as dots.

    Uses more relaxed parameters than _detect_dots (lower circularity,
    wider area range) and returns only blobs far from existing vertices.
    """
    gray = (
        cv2.cvtColor(graph_img, cv2.COLOR_BGR2GRAY)
        if len(graph_img.shape) == 3
        else graph_img.copy()
    )
    _, bw = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    # Dilate slightly to connect fragmented blobs
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    bw = cv2.dilate(bw, kernel, iterations=1)

    contours, _ = cv2.findContours(bw, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)

    candidates: list[tuple[int, int, float]] = []
    for c in contours:
        area = cv2.contourArea(c)
        if area < min_area or area > max_area:
            continue
        (cx, cy), radius = cv2.minEnclosingCircle(c)
        if radius < 2:
            continue
        circularity = area / (np.pi * radius * radius) if radius > 0 else 0
        # Accept anything somewhat round (not a thin line)
        if circularity < 0.15:
            continue
        # Aspect ratio check: not too elongated
        _, (mw, mh), _ = cv2.minAreaRect(c)
        if mw > 0 and mh > 0:
            aspect = max(mw, mh) / min(mw, mh)
            if aspect > 3.0:
                continue
        candidates.append((int(cx) + offset_x, int(cy) + offset_y, float(radius)))

    # Remove candidates too close to existing vertices
    min_dist = 20
    result: list[tuple[int, int, float]] = []
    for cx, cy, r in candidates:
        near_existing = False
        for v in existing_vertices:
            d = np.sqrt((cx - v.x) ** 2 + (cy - v.y) ** 2)
            if d < min_dist:
                near_existing = True
                break
        if near_existing:
            continue
        # Remove candidates too close to each other (keep larger)
        too_close = False
        for rx, ry, rr in result:
            if np.sqrt((cx - rx) ** 2 + (cy - ry) ** 2) < min_dist:
                too_close = True
                break
        if not too_close:
            result.append((cx, cy, r))

    # Sort by number of connections to existing vertices (most connected first)
    # This ensures we pick blobs that are actually part of the graph structure
    def _count_connections(bx: int, by: int) -> int:
        """Count dark pixel paths from blob to existing vertices."""
        bw_local = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1]
        h, w = bw_local.shape
        connected = 0
        for v in existing_vertices:
            vx, vy = v.x - offset_x, v.y - offset_y
            lbx, lby = bx - offset_x, by - offset_y
            dist = np.sqrt((lbx - vx) ** 2 + (lby - vy) ** 2)
            if dist < 10 or dist > 200:
                continue
            # Sample along line
            n_seg = max(10, int(dist))
            seg_start = n_seg // 5
            seg_end = 4 * n_seg // 5
            dark_cnt = 0
            for ti in range(seg_start, seg_end):
                frac = ti / n_seg
                px = int(lbx + frac * (vx - lbx))
                py = int(lby + frac * (vy - lby))
                if 0 <= px < w and 0 <= py < h:
                    patch = bw_local[
                        max(0, py - 1): py + 2,
                        max(0, px - 1): px + 2,
                    ]
                    if np.any(patch > 0):
                        dark_cnt += 1
            total = seg_end - seg_start
            if total > 0 and dark_cnt / total > 0.45:
                connected += 1
        return connected

    # Score and sort by connectivity
    scored = [(cx, cy, r, _count_connections(cx, cy)) for cx, cy, r in result]
    scored.sort(key=lambda x: -x[3])
    # Only keep blobs with at least 1 connection
    return [(cx, cy, r) for cx, cy, r, conn in scored if conn >= 1]


def _detect_vertices(graph_img: np.ndarray, offset_x: int = 0, offset_y: int = 0,
                     expected_vertex_count: int = 0,
                     hint_alphabet: Optional[str] = None) -> list[Vertex]:
    """
    Detect vertex labels using OCR, with dot/circle detection as cross-reference.
    Returns list of Vertex objects with coordinates in the original image space.
    """
    # Detect dots in the graph region (physical markers)
    dots = _detect_dots(graph_img, offset_x, offset_y)
    has_complex_bg = _has_complex_background(graph_img)
    
    # Strategy 1: Pure OCR (most reliable on simple backgrounds)
    vertices = _detect_vertices_via_ocr(graph_img, offset_x, offset_y,
                                        expected_vertex_count=expected_vertex_count,
                                        hint_alphabet=hint_alphabet)

    # Cross-reference OCR vertices with detected dots when we have a
    # meaningful number of dots (≥ 5) that account for a reasonable
    # fraction of OCR detections.  This filters false OCR hits from
    # complex textures (e.g. pumpkin) without affecting simple graphs
    # where vertex circles are too large to count as dots.
    #
    # However, skip cross-referencing when dot detection is incomplete
    # (fewer dots than expected vertices): in small images the dot
    # detector can miss vertex circles, and filtering by dots would
    # incorrectly remove valid OCR vertices.
    dots_are_reliable = (
        expected_vertex_count == 0
        or len(dots) >= expected_vertex_count
    )
    if len(dots) >= 5 and len(dots) >= len(vertices) * 0.5 and dots_are_reliable:
        vertices = _cross_reference_vertices_with_dots(vertices, dots)
        _assign_missing_labels(vertices, dots)
    
    # Strategy 2: If OCR found few vertices, try circle detection
    if len(vertices) < 4:
        vertices_circles = _detect_vertices_via_circles(graph_img, offset_x, offset_y)
        known_labels = {v.label for v in vertices}
        for v in vertices_circles:
            if v.label not in known_labels:
                vertices.append(v)
                known_labels.add(v.label)

    # Strategy 3: If we still have fewer vertices than expected and there
    # are unmatched dots, assign missing labels to those dot positions.
    if expected_vertex_count and len(vertices) < expected_vertex_count and dots:
        _assign_missing_labels(vertices, dots)

    # Strategy 4: If still short, detect dark blobs (vertex markers) via
    # relaxed contour analysis and assign remaining missing labels.
    if expected_vertex_count and len(vertices) < expected_vertex_count:
        extra_dots = _detect_vertex_blobs(graph_img, offset_x, offset_y, vertices)
        if extra_dots:
            _assign_missing_labels(vertices, extra_dots)

    # Refine positions of low-confidence boundary vertices
    _refine_suspicious_vertex_positions(graph_img, vertices, offset_x, offset_y)

    # Sort alphabetically
    vertices.sort(key=lambda v: v.label)
    return vertices


def _cross_reference_vertices_with_dots(
    vertices: list[Vertex], dots: list[tuple[int, int, float]],
    max_dist: float = 25.0,
) -> list[Vertex]:
    """Keep only vertices that are near an actual detected dot.
    
    Ensures at most one vertex per dot (highest confidence wins).
    """
    # Match each vertex to its nearest dot
    vertex_dot_map: dict[int, list[Vertex]] = {}  # dot_index -> list of vertices
    
    for v in vertices:
        best_dot_idx = -1
        best_dist = float('inf')
        for di, (dx, dy, dr) in enumerate(dots):
            dist = np.sqrt((v.x - dx)**2 + (v.y - dy)**2)
            if dist < best_dist and dist <= max_dist:
                best_dist = dist
                best_dot_idx = di
        if best_dot_idx >= 0:
            vertex_dot_map.setdefault(best_dot_idx, []).append(v)
    
    # For each dot, keep only the highest-confidence vertex
    filtered = []
    for dot_idx, verts in vertex_dot_map.items():
        best = max(verts, key=lambda v: v.confidence)
        # Snap vertex position to dot center
        dx, dy, dr = dots[dot_idx]
        best.x = dx
        best.y = dy
        filtered.append(best)
    
    return filtered


def _assign_missing_labels(
    vertices: list[Vertex], dots: list[tuple[int, int, float]]
):
    """For dots without an OCR label, assign the next available letter."""
    # Find dots that don't have a vertex
    unmatched_dots = []
    for dx, dy, dr in dots:
        has_vertex = False
        for v in vertices:
            dist = np.sqrt((v.x - dx)**2 + (v.y - dy)**2)
            if dist < 25:
                has_vertex = True
                break
        if not has_vertex:
            unmatched_dots.append((dx, dy, dr))
    
    if not unmatched_dots:
        return
    
    # Determine next available labels
    used_labels = {v.label for v in vertices}
    alphabet = detect_alphabet(used_labels) if used_labels else "latin"
    all_chars = get_ordered_alphabet(alphabet)
    available = [c for c in all_chars if c not in used_labels]
    
    for i, (dx, dy, dr) in enumerate(unmatched_dots):
        if i < len(available):
            label = available[i]
            vertices.append(Vertex(
                label=label,
                x=dx, y=dy,
                confidence=0.5,  # lower confidence for auto-assigned
                bbox=(dx - 10, dy - 10, dx + 10, dy + 10),
            ))


def _detect_vertices_via_circles(
    graph_img: np.ndarray, offset_x: int = 0, offset_y: int = 0
) -> list[Vertex]:
    """Detect circles (nodes), then OCR the letter inside each circle."""
    gray = cv2.cvtColor(graph_img, cv2.COLOR_BGR2GRAY) if len(graph_img.shape) == 3 else graph_img
    blurred = cv2.GaussianBlur(gray, (9, 9), 2)

    h, w = gray.shape[:2]
    # Estimate circle radius range based on image size
    min_r = max(8, int(min(h, w) * 0.02))
    max_r = int(min(h, w) * 0.08)
    min_dist = int(min(h, w) * 0.06)

    circles = cv2.HoughCircles(
        blurred,
        cv2.HOUGH_GRADIENT,
        dp=1.2,
        minDist=min_dist,
        param1=100,
        param2=30,
        minRadius=min_r,
        maxRadius=max_r,
    )

    if circles is None:
        # Try with more relaxed parameters
        circles = cv2.HoughCircles(
            blurred,
            cv2.HOUGH_GRADIENT,
            dp=1.5,
            minDist=min_dist // 2,
            param1=80,
            param2=20,
            minRadius=min_r,
            maxRadius=max_r * 2,
        )

    if circles is None:
        return []

    reader = get_reader()
    vertices = []
    seen_labels = set()

    circles = np.round(circles[0]).astype(int)

    for (cx, cy, r) in circles:
        # Extract region inside the circle with some padding
        pad = max(r + 5, int(r * 1.3))
        y1 = max(0, cy - pad)
        y2 = min(h, cy + pad)
        x1 = max(0, cx - pad)
        x2 = min(w, cx + pad)

        roi = graph_img[y1:y2, x1:x2]
        if roi.size == 0:
            continue

        # Upscale ROI for better OCR
        roi_h, roi_w = roi.shape[:2]
        scale = max(80 / roi_h, 80 / roi_w, 3.0)
        roi_big = cv2.resize(roi, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)

        # Add white border
        border = 20
        roi_big = cv2.copyMakeBorder(
            roi_big, border, border, border, border,
            cv2.BORDER_CONSTANT, value=(255, 255, 255)
        )

        # Try both Latin and Cyrillic
        for allowlist, corr_fn in [
            (string.ascii_uppercase, correct_to_letter),
            (CYRILLIC_UPPERCASE, correct_to_cyrillic_letter),
        ]:
            results = reader.readtext(
                roi_big,
                allowlist=allowlist,
                paragraph=False,
                min_size=3,
                text_threshold=0.15,
                low_text=0.1,
                mag_ratio=2.0,
            )

            for bbox, text, conf in results:
                text = text.strip().upper()
                label = corr_fn(text)
                if len(label) == 1 and is_valid_vertex_label(label) and label not in seen_labels:
                    vertex = Vertex(
                        label=label,
                        x=cx + offset_x,
                        y=cy + offset_y,
                        confidence=float(conf),
                        bbox=(x1 + offset_x, y1 + offset_y, x2 + offset_x, y2 + offset_y),
                    )
                    vertices.append(vertex)
                    seen_labels.add(label)
                    break  # One label per circle

    return vertices


def _fill_missing_with_enhanced_ocr(
    graph_img: np.ndarray,
    offset_x: int,
    offset_y: int,
    best: dict,
    missing: set[str],
    reader,
    alphabet: str = "latin",
) -> None:
    """Run CLAHE + sharpening enhanced OCR to find faint vertex labels.

    Updates *best* in-place with any newly found labels from *missing*.
    """
    allowlist = get_alphabet_chars(alphabet)
    correct_fn = correct_to_cyrillic_letter if alphabet == "cyrillic" else correct_to_letter

    gray = (
        cv2.cvtColor(graph_img, cv2.COLOR_BGR2GRAY)
        if len(graph_img.shape) == 3
        else graph_img.copy()
    )

    # Preprocessing variant 1: CLAHE + sharpening
    clahe = cv2.createCLAHE(clipLimit=4.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)
    kernel = np.array([[-1, -1, -1], [-1, 9, -1], [-1, -1, -1]])
    sharpened = cv2.filter2D(enhanced, -1, kernel)
    enhanced_3ch = cv2.cvtColor(sharpened, cv2.COLOR_GRAY2BGR)

    # Preprocessing variant 2: Otsu binary threshold (helps tiny labels)
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    binary_3ch = cv2.cvtColor(binary, cv2.COLOR_GRAY2BGR)

    gh, gw = gray.shape[:2]

    preprocessed_variants = [
        (enhanced_3ch, [3.0, 4.0]),       # CLAHE + sharpening at original scales
        (binary_3ch,   [4.0]),             # Otsu binary as fallback
    ]
    for prep_img, scales_for_variant in preprocessed_variants:
        for scale in scales_for_variant:
            if not missing:
                break
            ocr_img = cv2.resize(
                prep_img, None, fx=scale, fy=scale,
                interpolation=cv2.INTER_CUBIC,
            )
            results = reader.readtext(
                ocr_img,
                allowlist=allowlist,
                paragraph=False,
                min_size=1,
                text_threshold=0.08,
                low_text=0.08,
                mag_ratio=2.0,
            )
            for bbox, text, conf in results:
                label = correct_fn(text.strip().upper())
                if label not in missing:
                    continue
                pts = np.array(bbox)
                cx = int(np.mean(pts[:, 0]) / scale) + offset_x
                cy = int(np.mean(pts[:, 1]) / scale) + offset_y
                x1 = int(np.min(pts[:, 0]) / scale) + offset_x
                y1 = int(np.min(pts[:, 1]) / scale) + offset_y
                x2 = int(np.max(pts[:, 0]) / scale) + offset_x
                y2 = int(np.max(pts[:, 1]) / scale) + offset_y
                v = Vertex(
                    label=label, x=cx, y=cy,
                    confidence=float(conf),
                    bbox=(x1, y1, x2, y2),
                )
                if label not in best or conf > best[label].confidence:
                    best[label] = v
                    missing.discard(label)
        if not missing:
            break


def _refine_suspicious_vertex_positions(
    graph_img: np.ndarray,
    vertices: list[Vertex],
    offset_x: int,
    offset_y: int,
) -> None:
    """Correct positions of low-confidence vertices found near the image edge.

    When a faint label is detected by the enhanced-OCR pass, the OCR
    bounding box sometimes lands on noise at the image boundary rather
    than on the actual vertex.  This function finds the true position by
    searching for the dark-pixel location (not near any high-confidence
    vertex) that has the **most edge-like dark-pixel paths** to known
    vertices — i.e., the point that is most "connected" in the graph.

    Modifies *vertices* in-place.
    """
    gray = (
        cv2.cvtColor(graph_img, cv2.COLOR_BGR2GRAY)
        if len(graph_img.shape) == 3
        else graph_img.copy()
    )
    h, w = gray.shape
    _, bw = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    margin = min(h, w) * 0.08

    suspicious: list[Vertex] = []
    good: list[Vertex] = []
    for v in vertices:
        lx = v.x - offset_x
        ly = v.y - offset_y
        at_edge = lx < margin or lx > w - margin or ly < margin or ly > h - margin
        if at_edge and v.confidence < 0.40:
            suspicious.append(v)
        else:
            good.append(v)

    if not suspicious or len(good) < 3:
        return

    # Pre-compute good vertex local coords
    good_local = [(g.x - offset_x, g.y - offset_y) for g in good]

    def _count_connections(sx: int, sy: int) -> tuple[int, float]:
        """Count how many good vertices have a continuous dark-pixel path
        from (sx, sy).  Returns (n_connected, local_density)."""
        connected = 0
        for glx, gly in good_local:
            gdist = np.sqrt((sx - glx) ** 2 + (sy - gly) ** 2)
            if gdist > 160 or gdist < 15:
                continue
            n_seg = max(12, int(gdist))
            seg_start = n_seg // 5
            seg_end = 4 * n_seg // 5
            dark_cnt = 0
            seg_total = seg_end - seg_start
            for ti in range(seg_start, seg_end):
                frac = ti / n_seg
                px = int(sx + frac * (glx - sx))
                py = int(sy + frac * (gly - sy))
                if 0 <= px < w and 0 <= py < h:
                    patch = bw[
                        max(0, py - 1) : py + 2,
                        max(0, px - 1) : px + 2,
                    ]
                    if np.any(patch > 0):
                        dark_cnt += 1
            if seg_total > 0 and dark_cnt / seg_total > 0.45:
                connected += 1

        big_r = bw[max(0, sy - 8) : sy + 9, max(0, sx - 8) : sx + 9]
        density = float(np.sum(big_r > 0) / max(1, big_r.size))
        return connected, density

    for sv in suspicious:
        best_pos: tuple[int, int] | None = None
        best_conn = 0
        best_density = 0.0

        # Search every 3rd pixel on dark locations far from known vertices
        for sy in range(4, h - 4, 3):
            for sx in range(4, w - 4, 3):
                if bw[sy, sx] == 0:
                    continue

                # Must be far from all known vertices
                too_close = False
                for glx, gly in good_local:
                    if abs(sx - glx) + abs(sy - gly) < 20:
                        too_close = True
                        break
                if too_close:
                    continue

                conn, density = _count_connections(sx, sy)
                if conn > best_conn or (
                    conn == best_conn and density > best_density
                ):
                    best_conn = conn
                    best_density = density
                    best_pos = (sx + offset_x, sy + offset_y)

        if best_pos is not None and best_conn >= 2:
            sv.x, sv.y = best_pos


def _alphabet_score(
    good_vertices: list[Vertex],
    expected_vertex_count: int,
    alphabet: str,
    hint_alphabet: Optional[str] = None,
) -> float:
    """Compute a composite score for how well a set of OCR results fits
    the given alphabet.  Higher = better fit.

    Factors:
    - Number of good (conf >= 0.20) vertices found
    - Average confidence
    - Contiguity: labels should form A..A+N-1 (or А..А+N-1)
    - hint_alphabet bonus: strong boost if matches the hint from table
    """
    if not good_vertices:
        # Even with 0 vertices, give hint a small score so it beats 0-vertex non-hint
        return 5.0 if (hint_alphabet and hint_alphabet == alphabet) else 0.0

    n_found = len(good_vertices)
    avg_conf = float(np.mean([v.confidence for v in good_vertices]))

    # Contiguity: for N expected vertices, labels should be ordinals 0..N-1.
    # Penalize large gaps and labels far outside expected range.
    ords = sorted(label_ord(v.label) for v in good_vertices)
    n_exp = expected_vertex_count if expected_vertex_count > 0 else n_found

    # How many labels fall within the expected range [0, n_exp)?
    in_range = sum(1 for o in ords if 0 <= o < n_exp)
    contiguity = in_range / max(n_exp, 1)

    # Max ordinal penalty: if max ordinal >> expected, labels are likely
    # misread from another alphabet (e.g. Latin T=ord 19 for 7-vertex graph)
    max_ord = ords[-1] if ords else 0
    ord_penalty = 0.0
    if n_exp > 0 and max_ord >= n_exp * 1.5:
        ord_penalty = min(1.0, (max_ord - n_exp) / (n_exp * 2))

    # Hint bonus: strong signal from table labels (e.g. П1..Пn → cyrillic)
    hint_bonus = 0.0
    if hint_alphabet:
        if hint_alphabet == alphabet:
            hint_bonus = 3.0  # strong boost
        else:
            hint_bonus = -1.5  # penalty for mismatch

    score = (
        n_found * 2.0
        + avg_conf * 3.0
        + contiguity * 4.0
        - ord_penalty * 5.0
        + hint_bonus
    )
    return score


def _detect_vertices_via_ocr(
    graph_img: np.ndarray, offset_x: int = 0, offset_y: int = 0,
    expected_vertex_count: int = 0,
    hint_alphabet: Optional[str] = None,
) -> list[Vertex]:
    """Detect vertex labels using pure OCR on the whole graph region.
    Runs OCR at multiple scales and merges results, keeping the highest
    confidence detection per label.

    Always runs BOTH Latin and Cyrillic passes and picks the best one
    based on composite scoring (count, confidence, contiguity, hint).
    """
    gh, gw = graph_img.shape[:2]
    base_scale = max(600 / max(gh, gw), 2.0)
    scales = sorted(set([2.0, base_scale, 2.5, 3.0, 4.0]))

    # --- Always run BOTH alphabet passes ---
    lat_best = _ocr_pass_single_alphabet(
        graph_img, offset_x, offset_y, scales, alphabet="latin"
    )
    lat_good = [v for v in lat_best.values() if v.confidence >= 0.20]

    cyr_best = _ocr_pass_single_alphabet(
        graph_img, offset_x, offset_y, scales, alphabet="cyrillic"
    )
    cyr_good = [v for v in cyr_best.values() if v.confidence >= 0.20]

    # --- Score both alphabets ---
    lat_score = _alphabet_score(lat_good, expected_vertex_count, "latin", hint_alphabet)
    cyr_score = _alphabet_score(cyr_good, expected_vertex_count, "cyrillic", hint_alphabet)

    # Choose the best alphabet
    if cyr_score > lat_score:
        best = cyr_best
        chosen_alphabet = "cyrillic"
    else:
        best = lat_best
        chosen_alphabet = "latin"

    reader = get_reader() if chosen_alphabet == "latin" else get_reader_ru()

    # Filter: remove very low confidence results
    vertices = [v for v in best.values() if v.confidence >= 0.10]

    # ── Enhanced pass: CLAHE + sharpening ────────────────────────────
    found_labels = {v.label for v in vertices}
    if found_labels:
        sorted_labels = sorted(found_labels, key=lambda l: label_ord(l))
        # Find the main contiguous cluster (gap > 2 splits into new cluster)
        ords_list = [label_ord(l) for l in sorted_labels]
        enh_clusters: list[list[int]] = [[0]]  # indices into sorted_labels
        for i in range(1, len(ords_list)):
            if ords_list[i] - ords_list[i - 1] > 2:
                enh_clusters.append([])
            enh_clusters[-1].append(i)
        best_enh_cluster = max(enh_clusters, key=len)
        max_ord = ords_list[best_enh_cluster[-1]]

        # If we know expected_vertex_count, use it to expand the expected
        # range — OCR may have missed vertices beyond the current max_ord.
        if expected_vertex_count > 0:
            max_ord = max(max_ord, expected_vertex_count - 1)

        expected = expected_label_set(max_ord + 1, chosen_alphabet)
        missing = expected - found_labels
        # When expected_vertex_count is known from the table, be more generous:
        # allow up to half the expected vertices to be missing (the enhanced
        # OCR pass + dot-based fallback can recover them).
        if expected_vertex_count > 0:
            max_missing = max(3, expected_vertex_count // 2)
            max_missing_ratio = 0.55
        else:
            max_missing = 3
            max_missing_ratio = 0.4
        if missing and len(missing) <= max_missing and len(missing) <= max_missing_ratio * len(expected):
            _fill_missing_with_enhanced_ocr(
                graph_img, offset_x, offset_y, best, missing, reader,
                alphabet=chosen_alphabet,
            )
            vertices = [v for v in best.values() if v.confidence >= 0.05]

        # Remove labels outside the expected range
        vertices = [v for v in vertices if v.label in expected]

    # Remove duplicate positions
    vertices.sort(key=lambda v: -v.confidence)
    filtered: list[Vertex] = []
    for v in vertices:
        too_close = False
        for fv in filtered:
            dist = np.sqrt((v.x - fv.x) ** 2 + (v.y - fv.y) ** 2)
            if dist < 12:
                too_close = True
                break
        if not too_close:
            filtered.append(v)

    filtered.sort(key=lambda v: v.label)
    return filtered


def _ocr_pass_single_alphabet(
    graph_img: np.ndarray,
    offset_x: int,
    offset_y: int,
    scales: list[float],
    alphabet: str,
) -> dict[str, "Vertex"]:
    """Run multi-scale OCR for a single alphabet (latin or cyrillic).
    Returns dict of label -> best Vertex.
    """
    if alphabet == "cyrillic":
        reader = get_reader_ru()
        allowlist = CYRILLIC_UPPERCASE
        correct_fn = correct_to_cyrillic_letter
    else:
        reader = get_reader()
        allowlist = string.ascii_uppercase
        correct_fn = correct_to_letter

    valid_set = set(allowlist)
    best: dict[str, Vertex] = {}

    for scale in scales:
        ocr_img = cv2.resize(graph_img, None, fx=scale, fy=scale,
                             interpolation=cv2.INTER_CUBIC)

        results = reader.readtext(
            ocr_img,
            allowlist=allowlist,
            paragraph=False,
            min_size=3,
            text_threshold=0.1,
            low_text=0.1,
            mag_ratio=2.0,
        )

        for bbox, text, conf in results:
            text = text.strip().upper()
            if not text:
                continue

            pts = np.array(bbox)
            detections: list[tuple[str, int, int, tuple, float]] = []

            if len(text) > 1:
                n_chars = len(text)
                x_min = np.min(pts[:, 0])
                x_max = np.max(pts[:, 0])
                y_center = np.mean(pts[:, 1])
                char_width = (x_max - x_min) / n_chars

                for ci, ch in enumerate(text):
                    label = correct_fn(ch)
                    if len(label) == 1 and label in valid_set:
                        cx = int((x_min + char_width * (ci + 0.5)) / scale) + offset_x
                        cy = int(y_center / scale) + offset_y
                        bx1 = int((x_min + char_width * ci) / scale) + offset_x
                        bx2 = int((x_min + char_width * (ci + 1)) / scale) + offset_x
                        by1 = int(np.min(pts[:, 1]) / scale) + offset_y
                        by2 = int(np.max(pts[:, 1]) / scale) + offset_y
                        detections.append(
                            (label, cx, cy, (bx1, by1, bx2, by2), float(conf) * 0.7)
                        )
            else:
                label = correct_fn(text)
                if len(label) == 1 and label in valid_set:
                    cx = int(np.mean(pts[:, 0]) / scale) + offset_x
                    cy = int(np.mean(pts[:, 1]) / scale) + offset_y
                    x1 = int(np.min(pts[:, 0]) / scale) + offset_x
                    y1 = int(np.min(pts[:, 1]) / scale) + offset_y
                    x2 = int(np.max(pts[:, 0]) / scale) + offset_x
                    y2 = int(np.max(pts[:, 1]) / scale) + offset_y
                    detections.append(
                        (label, cx, cy, (x1, y1, x2, y2), float(conf))
                    )

            for label, cx, cy, bbox_t, c in detections:
                if c < 0.05:
                    continue
                v = Vertex(label=label, x=cx, y=cy, confidence=c, bbox=bbox_t)
                if label not in best or c > best[label].confidence:
                    best[label] = v

    return best


def _detect_edges_hough(
    graph_img: np.ndarray,
    vertices: list[Vertex],
    offset_x: int = 0,
    offset_y: int = 0,
    max_endpoint_dist: float = None,
) -> tuple[list[tuple[str, str]], list]:
    """
    Detect edges using Hough Line Transform.
    Match line endpoints to nearest vertices.
    Returns (edges, raw_lines_for_debug).
    """
    if len(vertices) < 2:
        return [], []

    gh, gw = graph_img.shape[:2]

    # Upscale small images for better line detection
    scale = 1.0
    if max(gh, gw) < 400:
        scale = max(400 / max(gh, gw), 2.0)
        work_img = cv2.resize(graph_img, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    else:
        work_img = graph_img.copy()

    gray = cv2.cvtColor(work_img, cv2.COLOR_BGR2GRAY) if len(work_img.shape) == 3 else work_img
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    # Create mask of vertex label regions (in scaled coordinates)
    text_mask = np.zeros_like(binary)
    for v in vertices:
        x1, y1, x2, y2 = v.bbox
        # Convert to local scaled coordinates
        pad_s = int(3 * scale)
        lx1 = max(0, int((x1 - offset_x) * scale) - pad_s)
        ly1 = max(0, int((y1 - offset_y) * scale) - pad_s)
        lx2 = min(work_img.shape[1], int((x2 - offset_x) * scale) + pad_s)
        ly2 = min(work_img.shape[0], int((y2 - offset_y) * scale) + pad_s)
        text_mask[ly1:ly2, lx1:lx2] = 255

    # Lines with text removed (used for sampling-based check)
    lines_only = cv2.bitwise_and(binary, cv2.bitwise_not(text_mask))

    # For Hough: slightly expanded mask to remove circles/markers around vertices
    kernel_size = max(5, int(8 * scale))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    expanded_mask = cv2.dilate(text_mask, kernel, iterations=1)
    lines_for_hough = cv2.bitwise_and(binary, cv2.bitwise_not(expanded_mask))

    # Clean up
    line_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    lines_for_hough = cv2.morphologyEx(lines_for_hough, cv2.MORPH_CLOSE, line_kernel, iterations=1)

    # Detect edges (Canny)
    edges_img = cv2.Canny(lines_for_hough, 50, 150, apertureSize=3)

    # Hough Line Transform
    wh, ww = work_img.shape[:2]
    min_line_len = max(10, int(min(wh, ww) * 0.05))
    lines = cv2.HoughLinesP(
        edges_img,
        rho=1,
        theta=np.pi / 180,
        threshold=max(15, int(20 * scale / 2)),
        minLineLength=min_line_len,
        maxLineGap=max(10, int(15 * scale)),
    )

    # Also try directly on binary without mask (for small images where masking
    # removes too much)
    edges_img2 = cv2.Canny(binary, 50, 150, apertureSize=3)
    lines2 = cv2.HoughLinesP(
        edges_img2,
        rho=1,
        theta=np.pi / 180,
        threshold=max(15, int(20 * scale / 2)),
        minLineLength=min_line_len,
        maxLineGap=max(10, int(15 * scale)),
    )

    all_lines = []
    if lines is not None:
        all_lines.extend(lines)
    if lines2 is not None:
        all_lines.extend(lines2)

    if not all_lines:
        # Last resort: try on original gray with lower threshold
        edges_orig = cv2.Canny(gray, 30, 100, apertureSize=3)
        lines3 = cv2.HoughLinesP(edges_orig, 1, np.pi/180, threshold=10,
                                  minLineLength=max(8, min_line_len//2), maxLineGap=int(20*scale))
        if lines3 is not None:
            all_lines.extend(lines3)

    if not all_lines:
        return [], []

    # --- Merge collinear line segments ---
    # Hough often breaks one long edge into many short fragments.
    # Merge fragments that are roughly collinear (similar angle, close
    # perpendicular distance) so the merged segment spans vertex-to-vertex.
    merged_lines = _merge_collinear_lines(
        [l[0] for l in all_lines], max_perp_dist=6 * scale, max_angle_diff=12
    )

    # Calculate max endpoint distance
    if max_endpoint_dist is None:
        if len(vertices) >= 2:
            dists = []
            for i in range(len(vertices)):
                for j in range(i + 1, len(vertices)):
                    d = np.sqrt(
                        (vertices[i].x - vertices[j].x) ** 2
                        + (vertices[i].y - vertices[j].y) ** 2
                    )
                    dists.append(d)
            max_endpoint_dist = np.mean(dists) * 0.35
        else:
            max_endpoint_dist = 50

    # Match line endpoints to vertices
    edge_set = set()
    raw_lines = []

    for x1, y1, x2, y2 in merged_lines:
        # Convert back to original image coords (undo scaling)
        ox1 = int(x1 / scale) + offset_x
        oy1 = int(y1 / scale) + offset_y
        ox2 = int(x2 / scale) + offset_x
        oy2 = int(y2 / scale) + offset_y

        raw_lines.append((ox1, oy1, ox2, oy2))

        v1 = _nearest_vertex(ox1, oy1, vertices, max_endpoint_dist)
        v2 = _nearest_vertex(ox2, oy2, vertices, max_endpoint_dist)

        if v1 is not None and v2 is not None and v1 != v2:
            edge = tuple(sorted([v1, v2]))
            edge_set.add(edge)

    # --- Intermediate vertex splitting ---
    # When a Hough line spans from V1 to V2 but another vertex V3 lies
    # close to the line segment between them, add split edges (V1,V3)
    # and (V3,V2).  This handles lines that pass through an intermediate
    # vertex, which Hough reports as one long line instead of two edges.
    split_edges = set()
    vmap = {v.label: v for v in vertices}
    for v1_label, v2_label in list(edge_set):
        v1 = vmap[v1_label]
        v2 = vmap[v2_label]
        dx = float(v2.x - v1.x)
        dy = float(v2.y - v1.y)
        seg_len = np.sqrt(dx * dx + dy * dy)
        if seg_len < 1:
            continue
        ux, uy = dx / seg_len, dy / seg_len
        for v3 in vertices:
            if v3.label in (v1_label, v2_label):
                continue
            # Projection of V3 onto line V1→V2
            proj = ux * (v3.x - v1.x) + uy * (v3.y - v1.y)
            # V3 must project between 10 % and 90 % of the segment
            if proj < seg_len * 0.1 or proj > seg_len * 0.9:
                continue
            # Perpendicular distance of V3 to line V1-V2
            perp = abs(dy * v3.x - dx * v3.y + v2.x * v1.y - v2.y * v1.x) / seg_len
            # Accept if close to the line AND small relative to edge length
            if perp <= 25.0 and perp / seg_len < 0.25:
                split_edges.add(tuple(sorted([v1_label, v3.label])))
                split_edges.add(tuple(sorted([v3.label, v2_label])))
    for e in split_edges:
        edge_set.add(e)

    # Supplementary: "pass-through" detection — a long Hough line that
    # passes close to two vertices (small perpendicular distance) even if
    # its endpoints don't land exactly on the vertices.
    pass_through_edges = _detect_edges_pass_through(
        merged_lines, vertices, offset_x, offset_y, scale,
        max_perp_dist=15.0 * scale,
        max_angle_diff=25.0,
    )
    for e in pass_through_edges:
        edge_set.add(e)

    # Sampling-based connectivity check (uses lines_only in scaled space)
    # Use a higher threshold to reduce false positives — only add edges
    # with strong dark-pixel evidence along the entire path.
    extra_edges = _check_vertex_pair_connectivity(
        lines_only, vertices, offset_x, offset_y, scale=scale,
        threshold_ratio=0.55,
        strict_mode=True,
    )
    for e in extra_edges:
        edge_set.add(e)

    edges = sorted(edge_set)
    return edges, raw_lines


def _detect_edges_pass_through(
    merged_lines: list[tuple[int, int, int, int]],
    vertices: list[Vertex],
    offset_x: int,
    offset_y: int,
    scale: float,
    max_perp_dist: float = 15.0,
    max_angle_diff: float = 35.0,
) -> set[tuple[str, str]]:
    """Detect edges by checking if a Hough line passes close to two vertices.
    
    Unlike endpoint matching, this catches lines that EXTEND BEYOND
    the vertices or lines where the vertex is in the middle.
    
    For each merged line, compute perpendicular distance to each vertex
    and check that the vertex projects onto the line segment (with slack).
    """
    edges = set()
    
    for lx1, ly1, lx2, ly2 in merged_lines:
        # Convert to original coords
        ox1 = lx1 / scale + offset_x
        oy1 = ly1 / scale + offset_y
        ox2 = lx2 / scale + offset_x
        oy2 = ly2 / scale + offset_y
        
        ldx = ox2 - ox1
        ldy = oy2 - oy1
        line_len = np.sqrt(ldx**2 + ldy**2)
        if line_len < 20:
            continue
        
        line_angle = np.degrees(np.arctan2(ldy, ldx)) % 180
        ux, uy = ldx / line_len, ldy / line_len
        
        # Find vertices close to this line
        nearby = []
        for v in vertices:
            # Perpendicular distance from vertex to line
            perp = abs(ldy * v.x - ldx * v.y + ox2 * oy1 - oy2 * ox1) / line_len
            if perp > max_perp_dist / scale:
                continue
            
            # Projection of vertex onto line direction
            proj = ux * (v.x - ox1) + uy * (v.y - oy1)
            
            # Check vertex is between endpoints (with generous slack)
            slack = line_len * 0.2 + 15
            if -slack <= proj <= line_len + slack:
                nearby.append((v, perp, proj))
        
        # Check pairs of nearby vertices
        for i in range(len(nearby)):
            for j in range(i + 1, len(nearby)):
                v1, perp1, proj1 = nearby[i]
                v2, perp2, proj2 = nearby[j]
                
                # Check direction: vertex pair direction should match line direction
                pair_angle = np.degrees(np.arctan2(v2.y - v1.y, v2.x - v1.x)) % 180
                angle_diff = abs(line_angle - pair_angle)
                angle_diff = min(angle_diff, 180 - angle_diff)
                
                if angle_diff < max_angle_diff:
                    edge = tuple(sorted([v1.label, v2.label]))
                    edges.add(edge)
    
    return edges


def _merge_collinear_lines(
    lines: list, max_perp_dist: float = 12, max_angle_diff: float = 12,
    max_along_gap: float = 40,
) -> list[tuple[int, int, int, int]]:
    """Merge collinear Hough line segments into longer lines.

    Two segments are merged when their angles are similar, they are
    close together perpendicularly, and the gap between them along
    their shared direction is not too large.
    """
    if not lines:
        return []

    # Represent each segment as (x1, y1, x2, y2, angle)
    segs = []
    for s in lines:
        x1, y1, x2, y2 = int(s[0]), int(s[1]), int(s[2]), int(s[3])
        angle = np.degrees(np.arctan2(y2 - y1, x2 - x1)) % 180
        segs.append((x1, y1, x2, y2, angle))

    n = len(segs)
    parent = list(range(n))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(i, j):
        pi, pj = find(i), find(j)
        if pi != pj:
            parent[pi] = pj

    # Group segments that are collinear and close
    for i in range(n):
        for j in range(i + 1, n):
            a1, a2 = segs[i][4], segs[j][4]
            # Angle difference (handle wrap-around at 180°)
            da = abs(a1 - a2)
            da = min(da, 180 - da)
            if da > max_angle_diff:
                continue

            x1i, y1i, x2i, y2i = segs[i][:4]
            x1j, y1j, x2j, y2j = segs[j][:4]

            # Perpendicular distance: project midpoint of j onto line of i
            dx, dy = x2i - x1i, y2i - y1i
            length = np.sqrt(dx * dx + dy * dy)
            if length < 1:
                continue
            mx, my = (x1j + x2j) / 2, (y1j + y2j) / 2
            perp = abs(dy * mx - dx * my + x2i * y1i - y2i * x1i) / length
            if perp > max_perp_dist:
                continue

            # Along-direction gap: project all 4 endpoints onto the line
            # direction and check if the segments overlap or are close
            ux, uy = dx / length, dy / length
            proj_i = [ux * x1i + uy * y1i, ux * x2i + uy * y2i]
            proj_j = [ux * x1j + uy * y1j, ux * x2j + uy * y2j]
            min_i, max_i = min(proj_i), max(proj_i)
            min_j, max_j = min(proj_j), max(proj_j)
            gap = max(0, max(min_i, min_j) - min(max_i, max_j))
            if gap > max_along_gap:
                continue

            union(i, j)

    # Build merged segments per group
    groups: dict[int, list[int]] = {}
    for i in range(n):
        g = find(i)
        groups.setdefault(g, []).append(i)

    merged = []
    for indices in groups.values():
        # Collect all endpoints
        pts = []
        for idx in indices:
            x1, y1, x2, y2 = segs[idx][:4]
            pts.extend([(x1, y1), (x2, y2)])

        if len(pts) < 2:
            continue

        # Find the two most distant points (extent of the merged line)
        best_d = 0
        best_p1, best_p2 = pts[0], pts[1]
        for pi in range(len(pts)):
            for pj in range(pi + 1, len(pts)):
                d = (pts[pi][0] - pts[pj][0]) ** 2 + (pts[pi][1] - pts[pj][1]) ** 2
                if d > best_d:
                    best_d = d
                    best_p1, best_p2 = pts[pi], pts[pj]

        merged.append((best_p1[0], best_p1[1], best_p2[0], best_p2[1]))

    return merged


def _nearest_vertex(
    x: int, y: int, vertices: list[Vertex], max_dist: float
) -> Optional[str]:
    """Find the nearest vertex label to point (x, y) within max_dist."""
    best_label = None
    best_dist = float("inf")

    for v in vertices:
        d = np.sqrt((x - v.x) ** 2 + (y - v.y) ** 2)
        if d < best_dist:
            best_dist = d
            best_label = v.label

    if best_dist <= max_dist:
        return best_label
    return None


def _check_vertex_pair_connectivity(
    binary_lines: np.ndarray,
    vertices: list[Vertex],
    offset_x: int,
    offset_y: int,
    threshold_ratio: float = 0.5,
    scale: float = 1.0,
    strict_mode: bool = False,
) -> set[tuple[str, str]]:
    """
    For each pair of vertices, check if there are enough dark pixels
    along the line between them to suggest an edge.
    This helps catch edges that HoughLines might miss.
    
    In strict_mode (for complex backgrounds), uses tighter radius
    and checks that pixels are consistently along the line, not
    just occasionally crossing it.
    """
    edges = set()
    h, w = binary_lines.shape[:2]

    for i in range(len(vertices)):
        for j in range(i + 1, len(vertices)):
            v1, v2 = vertices[i], vertices[j]
            # Local coords in scaled space
            x1 = int((v1.x - offset_x) * scale)
            y1 = int((v1.y - offset_y) * scale)
            x2 = int((v2.x - offset_x) * scale)
            y2 = int((v2.y - offset_y) * scale)

            # Sample points along the line
            n_samples = max(20, int(np.sqrt((x2 - x1) ** 2 + (y2 - y1) ** 2)))
            # Skip endpoints generously (near vertices: circles/text/labels)
            skip = max(5, n_samples // 4)

            white_count = 0
            total = 0

            r = 1 if strict_mode else 2

            for t in range(skip, n_samples - skip):
                frac = t / n_samples
                sx = int(x1 + frac * (x2 - x1))
                sy = int(y1 + frac * (y2 - y1))

                if 0 <= sx < w and 0 <= sy < h:
                    # Check a small neighborhood
                    region = binary_lines[
                        max(0, sy - r) : min(h, sy + r + 1),
                        max(0, sx - r) : min(w, sx + r + 1),
                    ]
                    if np.any(region > 0):
                        white_count += 1
                    total += 1

            if total > 0 and (white_count / total) >= threshold_ratio:
                # In strict mode, also check for "gaps" — if there are
                # long stretches without dark pixels, it's likely not a real edge
                if strict_mode:
                    max_gap = _check_max_gap(binary_lines, x1, y1, x2, y2,
                                             n_samples, skip, r)
                    # If the longest gap is more than 30% of the total,
                    # it's probably not a real edge
                    effective_len = n_samples - 2 * skip
                    if effective_len > 0 and max_gap / effective_len > 0.30:
                        continue
                
                edge = tuple(sorted([v1.label, v2.label]))
                edges.add(edge)

    return edges


def _check_max_gap(binary: np.ndarray, x1: int, y1: int, x2: int, y2: int,
                   n_samples: int, skip: int, r: int) -> int:
    """Check the longest gap (consecutive samples without dark pixels) along a line."""
    h, w = binary.shape[:2]
    max_gap = 0
    current_gap = 0
    
    for t in range(skip, n_samples - skip):
        frac = t / n_samples
        sx = int(x1 + frac * (x2 - x1))
        sy = int(y1 + frac * (y2 - y1))
        
        if 0 <= sx < w and 0 <= sy < h:
            region = binary[
                max(0, sy - r) : min(h, sy + r + 1),
                max(0, sx - r) : min(w, sx + r + 1),
            ]
            if np.any(region > 0):
                current_gap = 0
            else:
                current_gap += 1
                max_gap = max(max_gap, current_gap)
        else:
            current_gap += 1
            max_gap = max(max_gap, current_gap)
    
    return max_gap


def _detect_edges_contour(
    graph_img: np.ndarray,
    vertices: list[Vertex],
    offset_x: int = 0,
    offset_y: int = 0,
    max_dist_to_contour: float = 15.0,
) -> set[tuple[str, str]]:
    """Detect edges by finding vertices adjacent on the main outline contour.

    For images with complex backgrounds (e.g. pumpkin), edges follow the
    shape outline.  Vertices that sit on the contour and are consecutive
    (no other vertex between them along the contour) form outline edges.
    """
    gray = (
        cv2.cvtColor(graph_img, cv2.COLOR_BGR2GRAY)
        if len(graph_img.shape) == 3
        else graph_img
    )
    _, bw = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    contours, _ = cv2.findContours(bw, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return set()

    main_contour = max(contours, key=cv2.contourArea)
    contour_pts = main_contour.reshape(-1, 2)  # (N, 2)

    # Map each vertex to its nearest contour point
    on_contour: dict[str, int] = {}
    for v in vertices:
        lx = v.x - offset_x
        ly = v.y - offset_y
        dists = np.sqrt(
            (contour_pts[:, 0].astype(float) - lx) ** 2
            + (contour_pts[:, 1].astype(float) - ly) ** 2
        )
        min_idx = int(np.argmin(dists))
        if dists[min_idx] <= max_dist_to_contour:
            on_contour[v.label] = min_idx

    if len(on_contour) < 2:
        return set()

    # Sort vertices by their position along the contour
    sorted_on = sorted(on_contour.items(), key=lambda x: x[1])

    # Consecutive vertices on the contour (cyclic) are connected
    edges: set[tuple[str, str]] = set()
    for i in range(len(sorted_on)):
        j = (i + 1) % len(sorted_on)
        edge = tuple(sorted([sorted_on[i][0], sorted_on[j][0]]))
        edges.add(edge)

    return edges


def _prune_extra_vertices(
    vertices: list[Vertex], expected: int
) -> list[Vertex]:
    """Keep only *expected* vertices, removing duplicates / false positives.

    Strategy:
    1. Merge near-duplicates (different labels at almost the same position):
       keep the one with higher confidence.
    2. Prefer the contiguous range A..A+N-1 that contains the most high-
       confidence detections.
    3. If still too many, drop the lowest-confidence extras.
    """
    if len(vertices) <= expected:
        return vertices

    # --- Step 1: merge near-duplicates (distance < 25px) ----
    vertices_sorted = sorted(vertices, key=lambda v: -v.confidence)
    merged: list[Vertex] = []
    for v in vertices_sorted:
        is_dup = False
        for mv in merged:
            dist = np.sqrt((v.x - mv.x) ** 2 + (v.y - mv.y) ** 2)
            if dist < 25:
                is_dup = True
                break
        if not is_dup:
            merged.append(v)

    if len(merged) <= expected:
        merged.sort(key=lambda v: v.label)
        return merged

    # --- Step 2: prefer contiguous label range ----
    all_labels = sorted(set(v.label for v in merged), key=lambda l: label_ord(l))
    alphabet = detect_alphabet(set(all_labels))
    ordered = get_ordered_alphabet(alphabet)
    best_set: set[str] | None = None
    best_avg_conf = -1.0

    for start_idx in range(len(all_labels)):
        s_ord = label_ord(all_labels[start_idx])
        candidate = set(
            label_from_ord(s_ord + i, alphabet) for i in range(expected)
        ) & set(all_labels)
        if len(candidate) < expected:
            continue
        avg_conf = np.mean([
            max(v.confidence for v in merged if v.label == lbl)
            for lbl in candidate
        ])
        if avg_conf > best_avg_conf:
            best_avg_conf = avg_conf
            best_set = candidate

    if best_set and len(best_set) == expected:
        result = [v for v in merged if v.label in best_set]
        result.sort(key=lambda v: v.label)
        return result

    # --- Step 3: fallback — keep top-N by confidence ----
    merged.sort(key=lambda v: -v.confidence)
    result = merged[:expected]
    result.sort(key=lambda v: v.label)
    return result


def parse_graph(
    img: np.ndarray,
    table_right_x: Optional[int] = None,
    expected_vertex_count: Optional[int] = None,
    hint_alphabet: Optional[str] = None,
) -> GraphResult:
    """
    Main entry point: detect and parse the graph from the image.

    Args:
        img: Full input image (BGR).
        table_right_x: X coordinate of the right edge of the table (optional).
        expected_vertex_count: Expected number of vertices (from table size).
        hint_alphabet: 'latin' or 'cyrillic' hint from table labels (optional).
    """
    result = GraphResult()

    # 1. Find graph region
    gx, gy, gw, gh = _find_graph_region(img, table_right_x)
    graph_img = img[gy : gy + gh, gx : gx + gw]
    result.region_offset = (gx, gy)
    result.graph_region = graph_img.copy()

    # 2. Detect vertices
    evc = expected_vertex_count or 0
    vertices = _detect_vertices(graph_img, offset_x=gx, offset_y=gy,
                                expected_vertex_count=evc,
                                hint_alphabet=hint_alphabet)

    if not vertices:
        result.warnings.append("No vertices detected in graph region")
        return result

    # 2b. Prune extra vertices when we know the expected count from the table.
    #     If OCR detected more vertices than the table has rows, some are
    #     duplicates (same physical vertex detected twice at slightly different
    #     positions).  Keep only the expected count, preferring contiguous
    #     label range A..A+N-1 and higher confidence.
    if expected_vertex_count and len(vertices) > expected_vertex_count:
        vertices = _prune_extra_vertices(vertices, expected_vertex_count)

    result.vertices = vertices

    if vertices:
        result.avg_vertex_confidence = float(
            np.mean([v.confidence for v in vertices])
        )

    # 3. Detect edges
    edges, raw_lines = _detect_edges_hough(
        graph_img, vertices, offset_x=gx, offset_y=gy
    )

    # Also detect outline-contour adjacency edges — only useful for
    # images with complex backgrounds where edges follow a shape boundary.
    # On simple backgrounds this adds false positives.
    if _has_complex_background(graph_img):
        contour_edges = _detect_edges_contour(
            graph_img, vertices, offset_x=gx, offset_y=gy
        )
        for ce in contour_edges:
            if ce not in set(tuple(sorted(e)) for e in edges):
                edges.append(ce)

    result.edges = edges
    result.detected_lines = raw_lines

    if not edges:
        result.warnings.append("No edges detected in graph")

    return result

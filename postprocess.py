"""
Postprocessing: validation, symmetry detection, normalization of results.
"""

import re
import string

from table_parser import TableResult
from graph_parser import GraphResult, Vertex
from ocr_utils import detect_alphabet, expected_label_set, label_ord


def _numerics_look_like_misreads(numeric_values: list) -> bool:
    """Determine if numeric values in a mixed star/numeric table are likely
    OCR misreads of '*' marks rather than real edge weights.

    In a star-based table (where '*' = edge), the few numeric values are
    OCR artifacts like 0, 7, 8.  In a weighted table (where '*' = ∞/no-edge),
    numeric values are actual edge weights: diverse, often > 10.

    Returns True if the values look like misreads.
    """
    if not numeric_values:
        return True  # no numerics at all → star table is safe
    distinct = set(numeric_values)
    # Many distinct values suggest real weights, not misreads
    if len(distinct) > 3:
        return False
    # Large values suggest real weights
    if max(abs(v) for v in numeric_values) > 10:
        return False
    return True


def _label_sort_key(label):
    """Sort key for table labels that handles both int and string-with-number forms.

    Handles: int(1), str('П1'), str('A'), str('10'), etc.
    """
    if isinstance(label, (int, float)):
        return (0, int(label), "")
    m = re.search(r"(\d+)", str(label))
    if m:
        return (0, int(m.group(1)), str(label))
    return (1, 0, str(label))


def _extract_label_index(label) -> int | None:
    """Extract a 1-based numeric index from a label.

    Handles: int(3), str('П3'), str('3'), str('P3'), etc.
    Returns None if no index can be extracted.
    """
    if isinstance(label, (int, float)):
        return int(label)
    m = re.search(r"(\d+)", str(label))
    return int(m.group(1)) if m else None


def _autocorrect_indexed_labels(labels: list) -> list:
    """Attempt to correct OCR misreads in indexed labels like П1..Пn.

    Common errors:
    - 'Па' → 'П4' (Cyrillic а misread for 4)
    - 'n2' → 'П2' (Latin n misread for П)
    - 'nЗ' → 'П8' or 'П3' (Latin n + Cyrillic З(3-lookalike))
    - 'ПS' → 'П5' (Latin S misread for 5)
    Returns a corrected copy of labels, or the original if no pattern found.
    """
    # Character substitutions for digits
    _CHAR_TO_DIGIT = {
        'а': '4', 'a': '4',  # Cyrillic/Latin а → 4
        'S': '5', 's': '5',  # S → 5
        'З': '3', 'з': '3',  # Cyrillic З → 3
        'O': '0', 'o': '0', 'О': '0', 'о': '0',  # O → 0
        'l': '1', 'L': '1', 'I': '1',  # l/L/I → 1
        'B': '8', 'В': '8',  # B → 8
    }
    # Prefix substitutions
    _PREFIX_FIX = {
        'n': 'П', 'N': 'П', 'p': 'П', 'P': 'П',
        'п': 'П',
    }

    corrected = []
    for label in labels:
        if isinstance(label, (int, float)):
            corrected.append(label)
            continue
        s = str(label)
        if len(s) < 2:
            corrected.append(label)
            continue

        # Try to parse as prefix + digit
        prefix = s[:-1]
        suffix = s[-1]

        # Fix prefix
        new_prefix = prefix
        if len(prefix) == 1 and prefix in _PREFIX_FIX:
            new_prefix = _PREFIX_FIX[prefix]

        # Fix suffix (should be a digit)
        new_suffix = suffix
        if not suffix.isdigit():
            if suffix in _CHAR_TO_DIGIT:
                new_suffix = _CHAR_TO_DIGIT[suffix]

        new_label = new_prefix + new_suffix
        if new_label != s:
            corrected.append(new_label)
        else:
            corrected.append(label)

    return corrected


def _build_indexed_edges(table: TableResult) -> set[tuple[int, int]] | None:
    """For tables where row and col labels use different naming but both
    represent the same N vertices (e.g. rows=[1..7], cols=['П1'..'П7']),
    extract edges as pairs of 1-based indices.

    Returns a set of (i, j) pairs with i < j, or None if the table
    doesn't match the indexed pattern.
    """
    n_rows = len(table.row_labels)
    n_cols = len(table.col_labels)
    if n_rows != n_cols or n_rows == 0:
        return None

    # Check that row labels and col labels are different sets
    row_set = set(str(l) for l in table.row_labels)
    col_set = set(str(l) for l in table.col_labels)

    # If labels are identical AND all are ints, use normal path
    if row_set == col_set and all(isinstance(l, int) for l in table.row_labels):
        return None  # pure int labels → use normal path

    # For prefixed labels (П1..П8) with same row/col sets, continue
    # as indexed table — they need mapping to vertex labels.

    # Extract numeric indices from both label sets
    row_indices = [_extract_label_index(l) for l in table.row_labels]
    col_indices = [_extract_label_index(l) for l in table.col_labels]
    if None in row_indices or None in col_indices:
        return None

    # Both must map to 1..N
    if sorted(row_indices) != list(range(1, n_rows + 1)):
        return None
    if sorted(col_indices) != list(range(1, n_cols + 1)):
        return None

    # Build row_label→index and col_label→index mappings
    row_to_idx = {}
    for label, idx in zip(table.row_labels, row_indices):
        row_to_idx[label] = idx
    col_to_idx = {}
    for label, idx in zip(table.col_labels, col_indices):
        col_to_idx[label] = idx

    # Decide what counts as an edge: '*' or numeric.
    # For star-only tables (majority of non-diagonal cells are '*'),
    # ALL non-empty non-diagonal cells are edges (numeric values are
    # OCR misreads of '*' marks like 0, 8, etc.).
    star_count = 0
    numeric_count = 0
    numeric_values: list = []
    for c in table.cells:
        ri = row_to_idx.get(c.row)
        ci = col_to_idx.get(c.col)
        if ri is None or ci is None or ri == ci:
            continue
        if c.value == '*':
            star_count += 1
        elif isinstance(c.value, (int, float)):
            numeric_count += 1
            numeric_values.append(c.value)

    use_stars = (star_count > numeric_count
                 and _numerics_look_like_misreads(numeric_values))

    edges: set[tuple[int, int]] = set()
    for c in table.cells:
        ri = row_to_idx.get(c.row)
        ci = col_to_idx.get(c.col)
        if ri is None or ci is None or ri == ci:
            continue
        if use_stars:
            # In a star-only table, every non-empty non-diagonal cell
            # is an edge. Numeric values (0, 8, etc.) are OCR misreads.
            edges.add(tuple(sorted((ri, ci))))
        else:
            if isinstance(c.value, (int, float)):
                edges.add(tuple(sorted((ri, ci))))

    return edges if edges else None


def derive_edges_from_table(
    table: TableResult,
    graph: GraphResult,
) -> list[tuple[str, str]]:
    """Derive edge list from table cells (adjacency matrix).

    The table row/col labels (e.g. П1-П7) and the graph vertex labels
    (e.g. A-G) may use different naming schemes.  We find the bijection
    (isomorphism) that maps table labels → vertex labels such that the
    resulting edges have maximum overlap with the edges already detected
    visually in the graph (``graph.edges``).

    Returns the full set of edges under the best mapping, or ``[]``
    if no mapping is possible.
    """
    from itertools import permutations
    import numpy as np

    if not table.cells or not graph.vertices:
        return []

    vertex_labels = sorted(v.label for v in graph.vertices)
    n = len(vertex_labels)

    # ── Auto-correct OCR misreads in table labels before any path ──
    # Fix common OCR errors like Па→П4, n2→П2, ПS→П5, nЗ→П3
    corrected_rows = _autocorrect_indexed_labels(table.row_labels)
    corrected_cols = _autocorrect_indexed_labels(table.col_labels)
    if corrected_rows != list(table.row_labels) or corrected_cols != list(table.col_labels):
        # Build label maps and apply corrections to cells
        row_map = {}
        for old, new in zip(table.row_labels, corrected_rows):
            if old != new:
                row_map[old] = new
        col_map = {}
        for old, new in zip(table.col_labels, corrected_cols):
            if old != new:
                col_map[old] = new
        if row_map or col_map:
            for c in table.cells:
                if c.row in row_map:
                    c.row = row_map[c.row]
                if c.col in col_map:
                    c.col = col_map[c.col]
            table.row_labels[:] = corrected_rows
            table.col_labels[:] = corrected_cols

    # ── Special case: indexed table with different row/col label schemes ──
    # e.g. rows=[1..7], cols=['П1'..'П7'] both representing 7 vertices.
    indexed_edges = _build_indexed_edges(table)
    if indexed_edges is not None and len(table.row_labels) == n:
        # edges are (i, j) pairs of 1-based indices.
        # We need to find the best mapping: index → vertex_label.
        # Index k maps to vertex_labels[perm[k-1]].

        visual: set[tuple[str, str]] = set(tuple(sorted(e)) for e in graph.edges)
        vpos: dict[str, tuple[int, int]] = {v.label: (v.x, v.y) for v in graph.vertices}

        # Build proximity edges
        all_pairs_dist: list[tuple[float, str, str]] = []
        vlist = sorted(vpos.keys())
        for i_v, a in enumerate(vlist):
            for b in vlist[i_v + 1:]:
                dx = vpos[a][0] - vpos[b][0]
                dy = vpos[a][1] - vpos[b][1]
                d = (dx * dx + dy * dy) ** 0.5
                all_pairs_dist.append((d, a, b))
        all_pairs_dist.sort()
        n_proximity = len(indexed_edges)
        proximity: set[tuple[str, str]] = set()
        for _, a, b in all_pairs_dist[:n_proximity]:
            proximity.add(tuple(sorted((a, b))))

        def _apply_indexed(mapping):
            """mapping: dict[int, str] from 1-based index to vertex label."""
            return set(
                tuple(sorted([mapping[i], mapping[j]]))
                for i, j in indexed_edges
            )

        def _edge_dist_sum_indexed(mapped_edges):
            total = 0.0
            for a, b in mapped_edges:
                if a in vpos and b in vpos:
                    dx = vpos[a][0] - vpos[b][0]
                    dy = vpos[a][1] - vpos[b][1]
                    total += (dx * dx + dy * dy) ** 0.5
            return total

        indices = list(range(1, n + 1))

        # Ordinal (fast path for large N)
        ordinal_map = {k: vertex_labels[k - 1] for k in indices}
        if n > 10:
            return sorted(_apply_indexed(ordinal_map))

        n_table_idx = len(indexed_edges)
        max_vis = 0
        candidates: list[tuple[int, float, list]] = []
        for perm in permutations(vertex_labels):
            mapping = {k: perm[k - 1] for k in indices}
            mapped = _apply_indexed(mapping)
            vis_overlap = len(mapped & visual)
            dist = _edge_dist_sum_indexed(mapped)
            candidates.append((vis_overlap, dist, sorted(mapped)))
            if vis_overlap > max_vis:
                max_vis = vis_overlap

        # Filter to near-best visual overlap, then pick shortest distance
        threshold = max(max_vis - 1, 0)
        finalists = [(vis, dist, edges) for vis, dist, edges in candidates
                     if vis >= threshold]
        finalists.sort(key=lambda x: (-x[0], x[1]))

        best_edges = finalists[0][2] if finalists else []

        return best_edges

    # ── Normal path: row and col labels are from the same set ──

    # Auto-correct common OCR misreads in labels when one set is numeric
    # and the other has a single non-numeric label (e.g. 'L' instead of 1).
    _DIGIT_MISREADS = {'L': 1, 'l': 1, 'I': 1, 'O': 0, 'o': 0, 'S': 5, 'B': 8}
    row_all_int = all(isinstance(l, int) for l in table.row_labels)
    col_all_int = all(isinstance(l, int) for l in table.col_labels)

    if row_all_int and not col_all_int:
        label_map = {}
        for i, l in enumerate(table.col_labels):
            if not isinstance(l, int) and str(l) in _DIGIT_MISREADS:
                corrected = _DIGIT_MISREADS[str(l)]
                label_map[l] = corrected
                table.col_labels[i] = corrected
        # Also fix cell references
        if label_map:
            for c in table.cells:
                if c.col in label_map:
                    c.col = label_map[c.col]
    elif col_all_int and not row_all_int:
        label_map = {}
        for i, l in enumerate(table.row_labels):
            if not isinstance(l, int) and str(l) in _DIGIT_MISREADS:
                corrected = _DIGIT_MISREADS[str(l)]
                label_map[l] = corrected
                table.row_labels[i] = corrected
        if label_map:
            for c in table.cells:
                if c.row in label_map:
                    c.row = label_map[c.row]

    table_labels = sorted(
        set(table.row_labels) | set(table.col_labels), key=_label_sort_key
    )

    if len(table_labels) != n:
        return []

    # Unique table edges (unordered pairs)
    # Decide which cell values count as edges.
    # Count stars vs numeric off-diagonal cells to decide the table type.
    star_count = sum(
        1 for c in table.cells
        if c.value == '*' and c.row != c.col
    )
    numeric_values_normal = [
        c.value for c in table.cells
        if isinstance(c.value, (int, float)) and c.row != c.col
    ]
    numeric_count = len(numeric_values_normal)

    # Star-only table: majority are '*' AND the few numeric values look
    # like OCR misreads (small, few distinct).  If the numerics are real
    # weights (large, diverse), then '*' = ∞ (no edge) in a weighted table.
    is_star_table = (star_count > numeric_count
                     and _numerics_look_like_misreads(numeric_values_normal))

    table_edges: set[tuple] = set()
    for cell in table.cells:
        if cell.row == cell.col:
            continue  # skip diagonal
        if is_star_table:
            # In a star-only table, every non-empty non-diagonal cell
            # is an edge — numeric values are OCR misreads of '*'.
            pair = tuple(sorted([cell.row, cell.col], key=_label_sort_key))
            table_edges.add(pair)
        else:
            # Table uses numbers (weighted adjacency matrix).
            # Numeric cells are always edges.
            # '*' cells: if stars are the minority, they are OCR failures
            # on numbers (= edges).  If stars are the majority, '*' = ∞
            # (no edge) in a weighted table.
            is_edge = isinstance(cell.value, (int, float))
            if not is_edge and cell.value == '*' and star_count <= numeric_count:
                is_edge = True  # rare '*' = OCR failure on a number
            if is_edge:
                pair = tuple(sorted([cell.row, cell.col], key=_label_sort_key))
                table_edges.add(pair)
    if not table_edges:
        return []

    # All visually detected edges (from Hough + contour adjacency)
    visual: set[tuple[str, str]] = set(tuple(sorted(e)) for e in graph.edges)

    # Vertex position lookup (for proximity tiebreaker)
    vpos: dict[str, tuple[int, int]] = {v.label: (v.x, v.y) for v in graph.vertices}

    # --- Build proximity edges: the N closest vertex pairs (N = table edge count).
    #     Visual edge detection can be unreliable (especially for hub vertices
    #     with many connections through the centre), so proximity edges provide
    #     an independent geometric signal for the isomorphism scoring. ---
    all_pairs_dist: list[tuple[float, str, str]] = []
    vlist = sorted(vpos.keys())
    for i, a in enumerate(vlist):
        for b in vlist[i + 1:]:
            dx = vpos[a][0] - vpos[b][0]
            dy = vpos[a][1] - vpos[b][1]
            d = (dx * dx + dy * dy) ** 0.5
            all_pairs_dist.append((d, a, b))
    all_pairs_dist.sort()

    n_proximity = len(table_edges)
    proximity: set[tuple[str, str]] = set()
    for _, a, b in all_pairs_dist[:n_proximity]:
        proximity.add(tuple(sorted((a, b))))

    def _apply(mapping):
        return set(
            tuple(sorted([mapping[a], mapping[b]])) for a, b in table_edges
        )

    def _edge_dist_sum(mapped_edges):
        total = 0.0
        for a, b in mapped_edges:
            if a in vpos and b in vpos:
                dx = vpos[a][0] - vpos[b][0]
                dy = vpos[a][1] - vpos[b][1]
                total += (dx * dx + dy * dy) ** 0.5
        return total

    # --- Fast path: ordinal mapping ---
    ordinal = dict(zip(table_labels, vertex_labels))
    ordinal_edges = _apply(ordinal)
    ordinal_overlap = len(ordinal_edges & visual)

    n = len(table_labels)
    if n > 10:
        return sorted(ordinal_edges)

    # --- Find the best mapping. ---
    # Strategy: score each permutation by VISUAL overlap (actual detected edges).
    # Among all permutations, find the maximum visual overlap. Then filter to
    # candidates within 1 edge of that maximum. Among finalists, pick shortest
    # total edge distance (geometric plausibility).
    max_vis = 0
    candidates: list[tuple[int, float, list]] = []  # (vis_overlap, dist, edges)
    for perm in permutations(vertex_labels):
        mapping = dict(zip(table_labels, perm))
        mapped = _apply(mapping)
        vis_overlap = len(mapped & visual)
        dist = _edge_dist_sum(mapped)
        candidates.append((vis_overlap, dist, sorted(mapped)))
        if vis_overlap > max_vis:
            max_vis = vis_overlap

    # Filter to near-best visual overlap, then pick shortest distance
    threshold = max(max_vis - 1, 0)
    finalists = [(vis, dist, edges) for vis, dist, edges in candidates
                 if vis >= threshold]
    # Sort: prefer higher overlap, then shorter distance
    finalists.sort(key=lambda x: (-x[0], x[1]))

    best_edges = finalists[0][2] if finalists else []

    return best_edges if best_edges is not None else []


def check_symmetry(table: TableResult, tolerance: float = 0.0) -> bool:
    """
    Check if the table matrix is symmetric: value(i,j) == value(j,i).
    Only checks cell pairs where both (i,j) and (j,i) are present.
    Works with both int and string labels.
    """
    cell_map = {}
    for cell in table.cells:
        # Accept both numeric values and asterisks
        if not isinstance(cell.value, (int, float)) and cell.value != '*':
            continue
        cell_map[(cell.row, cell.col)] = cell.value

    symmetric_pairs = 0
    total_pairs = 0

    for (r, c), val in cell_map.items():
        if r != c and (c, r) in cell_map:
            total_pairs += 1
            if cell_map[(c, r)] == val:
                symmetric_pairs += 1

    if total_pairs == 0:
        return False

    ratio = symmetric_pairs / total_pairs
    return ratio >= (1.0 - tolerance)


def normalize_edges(edges: list[tuple[str, str]]) -> list[list[str]]:
    """
    Normalize edges: sort within each pair, sort the list, remove duplicates.
    """
    normalized = set()
    for e in edges:
        edge = tuple(sorted(e))
        normalized.add(edge)

    return sorted([list(e) for e in normalized])


def validate_table(table: TableResult) -> list[str]:
    """Validate table data and return warnings."""
    warnings = []

    # Check for duplicate cells
    seen = set()
    for cell in table.cells:
        key = (cell.row, cell.col)
        if key in seen:
            warnings.append(f"Duplicate cell at ({cell.row}, {cell.col})")
        seen.add(key)

    # Check value ranges (typical matrix values)
    for cell in table.cells:
        if isinstance(cell.value, (int, float)) and (cell.value < 0 or cell.value > 999):
            warnings.append(
                f"Unusual value {cell.value} at ({cell.row}, {cell.col})"
            )

    # Check labels are sequential (only for integer labels)
    if table.row_labels and all(isinstance(l, int) for l in table.row_labels):
        expected = list(range(1, len(table.row_labels) + 1))
        if table.row_labels != expected:
            warnings.append(
                f"Row labels are not sequential 1..N: {table.row_labels}"
            )

    if table.col_labels and all(isinstance(l, int) for l in table.col_labels):
        expected = list(range(1, len(table.col_labels) + 1))
        if table.col_labels != expected:
            warnings.append(
                f"Column labels are not sequential 1..N: {table.col_labels}"
            )

    return warnings


def validate_graph(graph: GraphResult) -> list[str]:
    """Validate graph data and return warnings."""
    warnings = []

    # Check vertex labels are unique
    labels = [v.label for v in graph.vertices]
    if len(labels) != len(set(labels)):
        warnings.append("Duplicate vertex labels detected")

    # Check edges reference valid vertices
    label_set = set(labels)
    for a, b in graph.edges:
        if a not in label_set:
            warnings.append(f"Edge references unknown vertex: {a}")
        if b not in label_set:
            warnings.append(f"Edge references unknown vertex: {b}")

    # Check for self-loops
    for a, b in graph.edges:
        if a == b:
            warnings.append(f"Self-loop detected: ({a}, {b})")

    return warnings


def postprocess(table: TableResult, graph: GraphResult) -> dict:
    """
    Run all postprocessing steps and return combined warnings + metadata.
    """
    warnings = []

    # Table validation
    warnings.extend(table.warnings)
    warnings.extend(validate_table(table))

    # Fix unexpected vertex labels heuristically
    _fix_vertex_labels(graph, warnings)

    # Graph validation
    warnings.extend(graph.warnings)
    warnings.extend(validate_graph(graph))

    # Symmetry check
    is_symmetric = check_symmetry(table)

    # Derive the authoritative edge set from the adjacency-matrix table.
    # The table encodes the complete graph structure; we find the correct
    # mapping between table labels and graph vertex labels, then replace
    # (or supplement) the visually detected edges.
    table_edges = derive_edges_from_table(table, graph)
    if table_edges:
        visual_set = set(tuple(sorted(e)) for e in graph.edges)
        table_set = set(table_edges)
        added = table_set - visual_set
        removed = visual_set - table_set
        if added or removed:
            graph.edges = list(table_set)
            parts = []
            if added:
                parts.append(f"added {len(added)} edge(s)")
            if removed:
                parts.append(f"removed {len(removed)} false positive(s)")
            warnings.append(
                f"Table cross-reference: {', '.join(parts)}"
            )

    # Normalize edges
    normalized_edges = normalize_edges(graph.edges)

    return {
        "is_symmetric": is_symmetric,
        "normalized_edges": normalized_edges,
        "warnings": warnings,
        "table_confidence": table.avg_confidence,
        "vertex_confidence": graph.avg_vertex_confidence,
    }


def _fix_vertex_labels(graph: GraphResult, warnings: list[str]):
    """
    Heuristic: if we have N vertices and some labels look like OCR errors,
    try to fix them by replacing with the expected ones.

    Only corrects labels that are *far* from the expected ordinal range
    (e.g. Ф(ord=20) for a 7-vertex graph is clearly an OCR misread of Г).
    Labels close to the expected range are considered legitimate — the
    graph may skip a letter (e.g. А-Ж + И, without З).
    """
    n = len(graph.vertices)
    if n == 0:
        return

    actual = set(v.label for v in graph.vertices)
    alphabet = detect_alphabet(actual)

    # Determine expected label set using detected alphabet
    expected = expected_label_set(n, alphabet)

    if actual == expected:
        return  # Already correct

    missing = sorted(expected - actual, key=lambda l: label_ord(l))
    extra = sorted(actual - expected, key=lambda l: label_ord(l))

    if len(missing) != len(extra):
        warnings.append(
            f"Vertex label mismatch: expected {sorted(expected)}, "
            f"got {sorted(actual)}, missing={missing}, extra={extra}"
        )
        return

    if not missing:
        return

    # ── Separate legitimate extras from correctable OCR errors ──────
    # For N vertices the expected ordinals are 0..N-1.  Labels with
    # ordinal ≤ N+1 are within or just past the expected range and may
    # be real (the graph might skip one letter).  Labels far beyond
    # (ordinal > N+1) are almost certainly OCR misreads.
    max_legitimate_ord = n + 1

    correctable_extra = []
    legitimate_extra = []
    for l in extra:
        if label_ord(l) > max_legitimate_ord:
            correctable_extra.append(l)
        else:
            legitimate_extra.append(l)

    # For each legitimate extra, remove the closest missing label
    # (it's not truly missing — the graph just uses a different letter).
    remaining_missing = list(missing)
    for le in sorted(legitimate_extra, key=label_ord):
        if remaining_missing:
            closest = min(remaining_missing,
                          key=lambda m: abs(label_ord(m) - label_ord(le)))
            remaining_missing.remove(closest)

    if not correctable_extra:
        return  # All extras are legitimate, nothing to correct

    if len(correctable_extra) != len(remaining_missing):
        warnings.append(
            f"Vertex label mismatch: expected {sorted(expected)}, "
            f"got {sorted(actual)}, missing={remaining_missing}, "
            f"extra={correctable_extra}"
        )
        return

    # Build mapping: assign each correctable extra to remaining missing.
    # Sort by confidence (lowest first = most likely wrong).
    extra_vertices = sorted(
        [v for v in graph.vertices if v.label in set(correctable_extra)],
        key=lambda v: v.confidence,
    )

    label_map = {}
    for i, v in enumerate(extra_vertices):
        if i < len(remaining_missing):
            label_map[v.label] = remaining_missing[i]

    if label_map:
        warnings.append(
            f"Auto-corrected vertex labels: {label_map}"
        )

    # Apply mapping to vertices
    for v in graph.vertices:
        if v.label in label_map:
            v.label = label_map[v.label]

    # Apply mapping to edges
    new_edges = []
    for a, b in graph.edges:
        a2 = label_map.get(a, a)
        b2 = label_map.get(b, b)
        new_edges.append((a2, b2))
    graph.edges = new_edges

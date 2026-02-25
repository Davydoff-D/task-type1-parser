"""
Debug visualization: draw detected table grid, vertices, edges on the image.
"""

import cv2
import numpy as np

from table_parser import TableResult
from graph_parser import GraphResult


def draw_debug(
    img: np.ndarray,
    table: TableResult,
    graph: GraphResult,
    show_raw_lines: bool = False,
) -> np.ndarray:
    """
    Draw debug overlay on a copy of the input image.

    Shows:
    - Table grid lines and cell values
    - Graph vertices with labels and confidence
    - Graph edges (detected lines)
    - Warnings
    """
    debug = img.copy()
    h, w = debug.shape[:2]

    # ── Table debug ──────────────────────────────────────────────────

    # Draw cell rectangles and values
    for cr in table.cell_rects:
        x1, y1, x2, y2 = cr["rect"]
        val = cr.get("value")
        if val is not None:
            # Green rectangle for non-empty cells
            cv2.rectangle(debug, (x1, y1), (x2, y2), (0, 200, 0), 1)
            text = str(val)
            cx = (x1 + x2) // 2 - 5
            cy = (y1 + y2) // 2 + 5
            cv2.putText(
                debug, text, (cx, cy),
                cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 0, 255), 1,
            )
        else:
            # Light gray for empty cells
            cv2.rectangle(debug, (x1, y1), (x2, y2), (180, 180, 180), 1)

    # Draw row/col labels
    if table.row_labels:
        y_offset = 20
        for i, lbl in enumerate(table.row_labels):
            cv2.putText(
                debug, f"R{i}: {lbl}", (5, y_offset + i * 15),
                cv2.FONT_HERSHEY_SIMPLEX, 0.35, (200, 100, 0), 1,
            )

    # ── Graph debug ──────────────────────────────────────────────────

    # Draw raw Hough lines (faint)
    if show_raw_lines and graph.detected_lines:
        for x1, y1, x2, y2 in graph.detected_lines:
            cv2.line(debug, (x1, y1), (x2, y2), (200, 200, 200), 1)

    # Draw edges (thick blue)
    vertex_map = {v.label: (v.x, v.y) for v in graph.vertices}
    for a, b in graph.edges:
        if a in vertex_map and b in vertex_map:
            pt1 = vertex_map[a]
            pt2 = vertex_map[b]
            cv2.line(debug, pt1, pt2, (255, 100, 0), 2)

    # Draw vertices (red circles + label text)
    for v in graph.vertices:
        color = (0, 0, 255) if v.confidence >= 0.5 else (0, 140, 255)
        cv2.circle(debug, (v.x, v.y), 8, color, 2)
        label_text = f"{v.label} ({v.confidence:.2f})"
        cv2.putText(
            debug, label_text, (v.x + 10, v.y - 5),
            cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1,
        )

    # ── Summary info ─────────────────────────────────────────────────

    info_lines = [
        f"Vertices: {len(graph.vertices)}  Edges: {len(graph.edges)}",
        f"Table cells: {len(table.cells)}",
        f"Row labels: {table.row_labels}",
        f"Col labels: {table.col_labels}",
    ]

    y_pos = h - 10 - len(info_lines) * 18
    for line in info_lines:
        cv2.putText(
            debug, line, (10, y_pos),
            cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 2,
        )
        cv2.putText(
            debug, line, (10, y_pos),
            cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1,
        )
        y_pos += 18

    return debug

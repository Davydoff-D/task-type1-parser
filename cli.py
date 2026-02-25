"""
CLI module: argument parsing and orchestration.
"""

import argparse
import json
import os
import sys
from pathlib import Path

import cv2

from table_parser import parse_table, TableResult
from graph_parser import parse_graph, GraphResult
from postprocess import postprocess
# debug_viz is imported lazily when --debug is used


def build_json(
    source_image: str,
    table: TableResult,
    graph: GraphResult,
    post: dict,
) -> dict:
    """Build the output JSON structure as specified in the task."""
    return {
        "task_type": 1,
        "source_image": os.path.basename(source_image),
        "table": {
            "row_labels": table.row_labels,
            "col_labels": table.col_labels,
            "cells": [
                {"row": c.row, "col": c.col, "value": c.value}
                for c in table.cells
                if isinstance(c.value, (int, float)) or c.value == '*'
            ],
            "is_symmetric_hint": post["is_symmetric"],
        },
        "graph": {
            "vertices": [v.label for v in graph.vertices],
            "edges": post["normalized_edges"],
        },
        "meta": {
            "confidence": {
                "table_ocr": round(post["table_confidence"], 3),
                "graph_ocr": round(post["vertex_confidence"], 3),
                "line_detection": round(
                    len(post["normalized_edges"]) / max(len(graph.detected_lines), 1),
                    3,
                ),
            },
            "warnings": post["warnings"],
        },
    }


def process_single(input_path: str, output_path: str, debug_output: str = None):
    """Process a single image file."""
    img = cv2.imread(input_path)
    if img is None:
        print(f"Error: cannot read image '{input_path}'", file=sys.stderr)
        sys.exit(1)

    print(f"Processing: {input_path}")
    print(f"  Image size: {img.shape[1]}x{img.shape[0]}")

    # 1. Parse table
    print("  Parsing table...")
    table = parse_table(img)
    print(f"    Found {len(table.cells)} non-empty cells")
    print(f"    Row labels: {table.row_labels}")
    print(f"    Col labels: {table.col_labels}")

    # Estimate table right boundary for graph detection
    table_right_x = None
    if table.cell_rects:
        table_right_x = max(r["rect"][2] for r in table.cell_rects)

    # 2. Parse graph
    expected_vertices = len(table.row_labels) if table.row_labels else None
    
    # Detect alphabet hint from table labels
    hint_alphabet = None
    if table.row_labels or table.col_labels:
        all_labels = table.row_labels + table.col_labels
        # If any label starts with П (Cyrillic prefix), suggest cyrillic
        if any(str(l).startswith('П') for l in all_labels):
            hint_alphabet = 'cyrillic'
    
    print("  Parsing graph...")
    graph = parse_graph(img, table_right_x=table_right_x,
                        expected_vertex_count=expected_vertices,
                        hint_alphabet=hint_alphabet)
    print(f"    Found {len(graph.vertices)} vertices: {[v.label for v in graph.vertices]}")
    print(f"    Found {len(graph.edges)} edges")

    # 3. Postprocess
    print("  Postprocessing...")
    post = postprocess(table, graph)

    if post["warnings"]:
        print(f"  Warnings ({len(post['warnings'])}):")
        for w in post["warnings"]:
            print(f"    - {w}")

    # 4. Build JSON
    result = build_json(input_path, table, graph, post)

    # 5. Save JSON
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    print(f"  Saved: {output_path}")

    # 6. Debug visualization (optional)
    if debug_output:
        from debug_viz import draw_debug
        debug_img = draw_debug(img, table, graph, show_raw_lines=True)
        cv2.imwrite(debug_output, debug_img)
        print(f"  Debug image saved: {debug_output}")

    return result


def main():
    parser = argparse.ArgumentParser(
        description="Parse task type 1 image (table + graph) → JSON",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python parse_task_type1.py --input task1.png --output task1.json
  python parse_task_type1.py --input task1.png --output task1.json --debug-output debug.png
  python parse_task_type1.py --input-dir ./images/ --output-dir ./results/
        """,
    )

    # Single file mode
    parser.add_argument("--input", "-i", help="Path to input image (.png, .jpg, .jpeg)")
    parser.add_argument("--output", "-o", help="Path to output JSON file")
    parser.add_argument("--debug-output", "-d", help="Path to debug visualization image")

    # Batch mode
    parser.add_argument("--input-dir", help="Path to directory with input images (batch mode)")
    parser.add_argument("--output-dir", help="Path to directory for output JSONs (batch mode)")

    args = parser.parse_args()

    # Validate arguments
    if args.input_dir:
        # Batch mode
        if not args.output_dir:
            parser.error("--output-dir is required when using --input-dir")

        input_dir = Path(args.input_dir)
        output_dir = Path(args.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        extensions = {".png", ".jpg", ".jpeg"}
        images = sorted(
            p for p in input_dir.iterdir()
            if p.suffix.lower() in extensions
        )

        if not images:
            print(f"No images found in {input_dir}")
            sys.exit(1)

        print(f"Batch mode: {len(images)} images found")
        for img_path in images:
            out_path = output_dir / (img_path.stem + ".json")
            debug_path = None
            if args.debug_output:
                debug_dir = Path(args.debug_output)
                debug_dir.mkdir(parents=True, exist_ok=True)
                debug_path = str(debug_dir / (img_path.stem + "_debug.png"))

            try:
                process_single(str(img_path), str(out_path), debug_path)
            except Exception as e:
                print(f"  ERROR processing {img_path}: {e}", file=sys.stderr)

    elif args.input:
        # Single file mode
        if not args.output:
            # Default output name
            args.output = Path(args.input).stem + ".json"

        process_single(args.input, args.output, args.debug_output)

    else:
        parser.error("Either --input or --input-dir is required")


if __name__ == "__main__":
    main()

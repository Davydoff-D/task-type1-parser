"""
parse_task_type1.py — Main entry point.
Parses an image with a table + graph and outputs structured JSON.

Usage:
    python parse_task_type1.py --input task1.png --output task1.json
    python parse_task_type1.py --input task1.png --output task1.json --debug-output debug.png
"""

from cli import main

if __name__ == "__main__":
    main()

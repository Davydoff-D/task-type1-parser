#!/usr/bin/env python3
"""
Run the parser on all test images and verify vertex/edge counts.

Usage:
    python run_tests.py
    python run_tests.py --data-dir ./data
"""

import argparse
import subprocess
import json
import sys
import os

TESTS = [
    ('download.png',   8, 11),
    ('download12.png', 7,  9),
    ('download13.png', 8, 10),
    ('download14.png', 7,  9),
    ('download15.png', 7, 11),
    ('download16.png', 8, 11),
    ('download17.png', 8, 10),
    ('download18.png', 7, 10),
    ('download19.png', 7,  9),
    ('download20.png', 7,  9),
    ('download21.png', 7,  9),
    ('download22.png', 8, 11),
    ('download23.png', 7, 10),
    ('download24.png', 8, 11),
    ('download25.png', 7, 10),
    ('download26.png', 8, 10),
    ('download27.png', 7,  9),
    ('download28.png', 7, 10),
    ('download29.png', 7, 12),
    ('download30.png', 7, 10),
    ('download31.png', 7,  9),
    ('download32.png', 8, 10),
    ('download33.png', 6,  7),
    ('download34.png', 8, 11),
    ('download35.png', 8, 11),
]


def main():
    parser = argparse.ArgumentParser(description="Run parser tests on dataset")
    parser.add_argument("--data-dir", default="data",
                        help="Directory containing test images (default: data)")
    args = parser.parse_args()

    data_dir = args.data_dir
    ok = 0
    total = 0

    for fname, ev, ee in TESTS:
        input_path = os.path.join(data_dir, fname)
        if not os.path.exists(input_path):
            print(f'SKIP {fname}: not found in {data_dir}/')
            continue

        total += 1
        output_path = os.path.join(data_dir, fname.replace('.png', '.json'))

        r = subprocess.run(
            [sys.executable, 'cli.py', '--input', input_path, '--output', output_path],
            capture_output=True, text=True)

        if r.returncode != 0:
            print(f'FAIL {fname}: exit {r.returncode}')
            if r.stderr:
                print(r.stderr[-400:])
            continue

        with open(output_path) as f:
            d = json.load(f)

        g = d['graph']
        v = len(g['vertices'])
        e = len(g['edges'])
        tag = 'OK' if v == ev and e == ee else 'FAIL'

        if tag == 'FAIL':
            print(f'{tag} {fname}: V={v}/{ev} E={e}/{ee}  vertices={sorted(g["vertices"])}')
        else:
            print(f'{tag} {fname}: V={v} E={e}')
            ok += 1

    print(f'\n{ok}/{total} passed')
    return 0 if ok == total else 1


if __name__ == '__main__':
    sys.exit(main())

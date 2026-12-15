"""Extract and execute runnable fenced Python snippets from a Markdown file."""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

FENCE_OPEN_RE = re.compile(r"^([ \t]*)(`{3,}|~{3,})[ \t]*(.*)$")
PYTHON_LANGS = {"python", "py"}
SKIP_TOKENS = {"no-run", "norun", "skip"}


@dataclass(frozen=True)
class Snippet:
    index: int
    start_line: int
    info: str
    code: str


def _is_closing_fence(line: str, fence_char: str, fence_len: int) -> bool:
    """Return True when line closes an open code fence."""
    trailing = line.strip()
    return (
        trailing.startswith(fence_char * fence_len)
        and trailing == fence_char * len(trailing)
    )


def _is_runnable_python(fence_info: str) -> bool:
    """Return True when fence metadata indicates a runnable Python block."""
    tokens = [tok.lower() for tok in fence_info.split()]
    return bool(tokens) and tokens[0] in PYTHON_LANGS and not (SKIP_TOKENS & set(tokens[1:]))


def extract_python_snippets(markdown_text: str) -> list[Snippet]:
    """Return runnable fenced Python blocks in document order."""
    snippets: list[Snippet] = []
    lines = markdown_text.splitlines()
    in_fence = False
    fence_char = ""
    fence_len = 0
    fence_info = ""
    start_line = 0
    buffer: list[str] = []

    for lineno, line in enumerate(lines, start=1):
        if not in_fence:
            match = FENCE_OPEN_RE.match(line)
            if match:
                fence = match.group(2)
                in_fence = True
                fence_char = fence[0]
                fence_len = len(fence)
                fence_info = match.group(3).strip()
                start_line = lineno + 1
                buffer = []
            continue

        if _is_closing_fence(line, fence_char, fence_len):
            if _is_runnable_python(fence_info):
                snippets.append(
                    Snippet(
                        index=len(snippets) + 1,
                        start_line=start_line,
                        info=fence_info,
                        code="\n".join(buffer) + "\n",
                    )
                )
            in_fence = False
            buffer = []
        else:
            buffer.append(line)

    if in_fence:
        raise ValueError(f"Unclosed code fence starting near line {start_line}")
    return snippets


def run_snippet(snippet: Snippet, timeout: float) -> tuple[bool, float, str]:
    """Execute one Python snippet in a subprocess with MPLBACKEND=Agg."""
    env = os.environ.copy()
    env["MPLBACKEND"] = "Agg"

    t0 = time.perf_counter()
    try:
        proc = subprocess.run(
            [sys.executable, "-c", snippet.code],
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
    except subprocess.TimeoutExpired:
        elapsed = time.perf_counter() - t0
        return False, elapsed, f"Timed out after {timeout:.1f} s"

    elapsed = time.perf_counter() - t0
    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout or f"Exit status {proc.returncode}").strip()
        return False, elapsed, detail
    return True, elapsed, ""


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run every fenced Python block in a Markdown file."
    )
    parser.add_argument(
        "path",
        nargs="?",
        default="README.md",
        type=Path,
        help="Markdown file to check (default: README.md).",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=10.0,
        help="Per-snippet timeout in seconds (default: 10).",
    )
    args = parser.parse_args(argv)

    if not args.path.is_file():
        print(f"ERROR: file not found: {args.path}", file=sys.stderr)
        return 2

    snippets = extract_python_snippets(args.path.read_text(encoding="utf-8"))
    if not snippets:
        print(f"ERROR: no runnable Python snippets found in {args.path}", file=sys.stderr)
        return 1

    failed = 0
    for snippet in snippets:
        ok, elapsed, detail = run_snippet(snippet, args.timeout)
        status = "PASS" if ok else "FAIL"
        print(f"[{status}] snippet #{snippet.index} (line {snippet.start_line}): {elapsed:.3f} s")
        if not ok:
            failed += 1
            print(detail, file=sys.stderr)

    print(f"Checked {len(snippets)} snippet(s) in {args.path}: {len(snippets) - failed} passed, {failed} failed")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())

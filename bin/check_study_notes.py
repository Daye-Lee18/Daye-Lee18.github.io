#!/usr/bin/env python3
"""Check study notes before they go into a pull request.

Usage:
    python3 bin/check_study_notes.py [FILE ...]

With no FILE, checks every .md file under _study/ and every paper review
(kind: paper) under _posts/ that differs from origin/main.
Exits 1 and prints one line per problem if anything is wrong.

Checks:
  - front matter is valid YAML with layout, title, description, category,
    importance and permalink
  - permalink starts and ends with "/" and is not used by any other study note
  - code fences are closed and <details> tags are balanced
  - Liquid ({{ ... }} / {% ... %}) appears only as {{ '...' | relative_url }}
    or inside {% raw %} ... {% endraw %}, so the Jekyll build cannot break
  - no "~~" (kramdown would turn it into strikethrough)
  - if a note sets `thumbnail`, that image file exists
"""
import pathlib
import re
import subprocess
import sys

import yaml

ROOT = pathlib.Path(__file__).resolve().parent.parent
STUDY = ROOT / "_study"
POSTS = ROOT / "_posts"
REQUIRED = ["layout", "title", "description", "category", "importance", "permalink"]
# Paper reviews live in _posts/ as blog posts, not in the study collection.
REQUIRED_PAPER = ["layout", "title", "description", "date", "authors", "year", "permalink"]
ALLOWED_LIQUID = re.compile(r"\{\{\s*'[^']*'\s*\|\s*relative_url\s*\}\}")


def split_front_matter(text):
    if not text.startswith("---\n"):
        return None, text
    end = text.find("\n---\n", 4)
    if end == -1:
        return None, text
    return text[4:end], text[end + 5 :]


def changed_files():
    out = subprocess.run(
        ["git", "diff", "--name-only", "--diff-filter=AM", "origin/main", "--", "_study", "_posts"],
        cwd=ROOT, capture_output=True, text=True, check=True,
    ).stdout.split()
    files = [ROOT / p for p in out if p.endswith(".md")]
    return [f for f in files if f.parent != POSTS or "\nkind: paper\n" in f.read_text(encoding="utf-8")]


def all_permalinks(skip):
    seen = {}
    for path in list(STUDY.rglob("*.md")) + list(POSTS.glob("*.md")):
        if path.resolve() in skip:
            continue
        fm, _ = split_front_matter(path.read_text(encoding="utf-8"))
        try:
            data = yaml.safe_load(fm) if fm else None
        except yaml.YAMLError:
            continue
        if isinstance(data, dict) and data.get("permalink"):
            seen[data["permalink"]] = path.relative_to(ROOT)
    return seen


def check(path, others):
    problems = []
    rel = path.relative_to(ROOT)
    text = path.read_text(encoding="utf-8")
    fm, body = split_front_matter(text)
    if fm is None:
        return [f"{rel}: front matter (--- ... ---) is missing"]
    try:
        data = yaml.safe_load(fm)
    except yaml.YAMLError as e:
        return [f"{rel}: front matter is not valid YAML: {e}"]
    if not isinstance(data, dict):
        return [f"{rel}: front matter is not a mapping"]
    is_index = data.get("topic_index") or data.get("series_index")
    is_paper = data.get("kind") == "paper"
    required = ["layout", "title", "permalink"] if is_index else REQUIRED_PAPER if is_paper else REQUIRED
    for key in required:
        if data.get(key) in (None, ""):
            problems.append(f"{rel}: front matter key '{key}' is missing")
    link = data.get("permalink", "")
    prefix = "/blog/papers/" if is_paper else "/study/"
    if link and not (link.startswith(prefix) and link.endswith("/")):
        problems.append(f"{rel}: permalink must start with {prefix} and end with /")
    if link in others:
        problems.append(f"{rel}: permalink {link} is already used by {others[link]}")
    if not is_index and not is_paper and not isinstance(data.get("importance"), (int, float)):
        problems.append(f"{rel}: importance must be a number")

    thumb = data.get("thumbnail")
    if thumb and not (ROOT / str(thumb).lstrip("/")).is_file():
        problems.append(f"{rel}: thumbnail {thumb} does not exist")

    if len(re.findall(r"^\s*```", body, flags=re.M)) % 2:
        problems.append(f"{rel}: a ``` code fence is not closed")
    if body.count("<details") != body.count("</details>"):
        problems.append(f"{rel}: <details> and </details> counts differ")
    if "~~" in body:
        problems.append(f"{rel}: '~~' found (renders as strikethrough)")

    stripped = re.sub(r"\{%\s*raw\s*%\}.*?\{%\s*endraw\s*%\}", "", body, flags=re.S)
    stripped = ALLOWED_LIQUID.sub("", stripped)
    for n, line in enumerate(stripped.splitlines(), 1):
        if "{{" in line or "{%" in line:
            problems.append(
                f"{rel}: Liquid-like '{{{{' or '{{%' outside {{% raw %}} (near: {line.strip()[:60]})"
            )
    return problems


def main():
    files = [pathlib.Path(a).resolve() for a in sys.argv[1:]] or changed_files()
    if not files:
        print("no changed study notes")
        return 0
    others = all_permalinks(skip=set(files))
    seen_here = {}
    problems = []
    for f in files:
        problems += check(f, others)
        fm, _ = split_front_matter(f.read_text(encoding="utf-8"))
        try:
            link = (yaml.safe_load(fm) or {}).get("permalink")
        except Exception:
            link = None
        if link and link in seen_here:
            problems.append(f"{f.relative_to(ROOT)}: permalink {link} repeats {seen_here[link]}")
        elif link:
            seen_here[link] = f.relative_to(ROOT)
    for p in problems:
        print(p)
    print(f"checked {len(files)} file(s), {len(problems)} problem(s)")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())

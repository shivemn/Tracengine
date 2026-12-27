"""Static analysis only. Never execute, install, import or unpack repository contents."""

import ast
import json
import re
from collections import Counter
from pathlib import PurePosixPath

from .core import MIB, archive, clean, report, require, utf8
from .detectors import predict, python_features, weights

LANGS = {
    ".py": "Python",
    ".ts": "TypeScript",
    ".tsx": "TypeScript",
    ".js": "JavaScript",
    ".jsx": "JavaScript",
    ".java": "Java",
    ".cpp": "C++",
    ".c": "C",
    ".cs": "C#",
    ".go": "Go",
    ".rs": "Rust",
    ".rb": "Ruby",
    ".php": "PHP",
    ".swift": "Swift",
    ".lua": "Lua",
    ".gd": "GDScript",
    ".kt": "Kotlin",
    ".html": "HTML",
    ".css": "CSS",
    ".sql": "SQL",
    ".sh": "Shell",
    ".dart": "Dart",
    ".vue": "Vue",
    ".mjs": "JavaScript",
}
IGNORE = {
    ".git",
    "vendor",
    "node_modules",
    "dist",
    "out",
    "build",
    "target",
    "__pycache__",
    ".next",
    ".venv",
    "venv",
    "coverage",
    "third_party",
}
MARKER = re.compile(
    r"(?i)\b(?:ai[- ](?:generated|assisted|written)|"
    r"(?:generated|written|created|assisted|edited|refactored)\s+(?:with|by|using)\s+"
    r"(?:(?:an?|github|anthropic|google)\s+)?"
    r"(?:ai|chatgpt|copilot|claude|cursor|openai|codex|gemini))\b"
)
TYPES = ("ai", "human", "mixed", "unknown")


def sources(name, data):
    if name.lower().endswith(".zip"):
        with archive(data) as z:
            entries = [f for f in z.infolist() if not f.is_dir()]
            roots = {e.filename.split("/")[0] for e in entries}
            strip = len(roots) == 1 and all("/" in e.filename for e in entries)
            for e in entries:
                path = e.filename.split("/", 1)[1] if strip else e.filename
                p = PurePosixPath(path)
                if (
                    set(p.parts) & IGNORE
                    or p.suffix.lower() not in LANGS
                    or path.endswith((".min.js", ".min.css", ".generated.ts", ".g.cs"))
                    or e.file_size > MIB
                ):
                    yield None, None
                else:
                    yield path, z.read(e)
    else:
        require(
            len(data) <= MIB and PurePosixPath(name).suffix.lower() in LANGS,
            "Unsupported source type or file over 1 MiB.",
        )
        yield name, data


def parse_trace(blob, revision):
    if not blob:
        return {}
    require(len(blob) <= MIB, "Trace exceeds 1 MiB.")
    record = json.loads(utf8(blob))
    require(
        isinstance(record, dict) and isinstance(record.get("files"), list),
        "Expected one Agent Trace JSON record.",
    )
    if revision:
        require(
            record.get("vcs", {}).get("revision") == revision,
            "Trace revision does not match the repository snapshot.",
        )
    result = {}
    spans = 0
    for entry in record["files"]:
        path = entry["path"]
        require(isinstance(path, str) and path not in result, "Duplicate or invalid trace file.")
        result[path] = []
        for conv in entry["conversations"]:
            for part in conv["ranges"]:
                label = part.get("contributor", conv.get("contributor", {})).get("type", "unknown")
                a, b = part["start_line"], part["end_line"]
                require(
                    type(a) is int and type(b) is int and 1 <= a <= b and label in TYPES,
                    "Invalid attribution range.",
                )
                spans += b - a + 1
                require(spans <= 1_000_000, "Too many trace line references.")
                result[path].append((a, b, label))
    return result


def analyze(name, data, trace=None, revision=None, estimate=False):
    attribution = parse_trace(trace, revision)
    langs = Counter()
    totals = Counter()
    files = []
    scored = flagged = 0
    skipped = marked = functions = 0
    for path, blob in sources(name, data):
        if path is None:
            skipped += 1
            continue
        try:
            text = utf8(blob)
        except ValueError:
            skipped += 1
            continue
        lines = text.splitlines()
        if not lines:
            skipped += 1
            continue
        require(len(lines) + totals.total() <= 400_000, "Limit of 400,000 source lines exceeded.")
        lang = LANGS[PurePosixPath(path).suffix.lower()]
        langs[lang] += len(lines)
        signal = None
        if lang == "Python":
            try:
                tree = ast.parse(text)
                if estimate and scored < 200:
                    features = python_features(text, tree)
                    if features is not None:
                        value, flag = predict(weights("python"), features)
                        signal = {"score": value, "flag": flag}
                        scored += 1
                        flagged += int(flag)
                functions += sum(
                    isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) for n in ast.walk(tree)
                )
            except (SyntaxError, ValueError, RecursionError):
                pass
        tags = {}
        for start, end, label in attribution.pop(path, []):
            require(end <= len(lines), "Trace ranges exceed source length. Check the revision.")
            for number in range(start, end + 1):
                tags[number] = label if tags.get(number, label) == label else "unknown"
        count = Counter(tags.values())
        count["unknown"] += len(lines) - len(tags)
        totals.update(count)
        disclosure_lines = []
        for number, line in enumerate(lines, 1):
            if MARKER.search(line):
                disclosure_lines.append(number)
                if len(disclosure_lines) == 5:
                    break
        marker = bool(disclosure_lines)
        marked += int(marker)
        files.append(
            dict(
                path=clean(path, 200),
                language=lang,
                lines=len(lines),
                ai=count["ai"],
                marker=marker,
                disclosure_lines=disclosure_lines,
                style=signal,
            )
        )
    require(files, "No supported UTF-8 source files found.")
    total = totals.total()
    r = report(
        "code",
        "Source inventory",
        "Line counts include comments and blank lines. No project code was executed.",
    )
    r["metrics"] = [
        ["Source files", str(len(files))],
        ["Lines", f"{total:,}"],
        ["Languages", str(len(langs))],
    ]
    r["findings"] = [
        ["Lines by language", ", ".join(f"{k} · {v:,}" for k, v in langs.most_common())],
        [
            "AI disclosure clues",
            f"{marked} files contain a possible AI disclosure phrase. The first five matches per file can include examples or copied comments.",
        ],
        [
            "Coverage",
            f"{skipped} files excluded or unsupported. {functions} function definitions found in parseable Python.",
        ],
    ]
    if estimate:
        params = weights("python")
        r["python_probe"] = {
            "model": params["version"],
            "threshold": params["threshold"],
            "scored": scored,
            "flagged": flagged,
        }
        r["findings"].append(
            [
                "Experimental Python model",
                f"{flagged} of {scored} assessed files reached the review threshold ({params['threshold']:.3f})."
                if scored
                else "No eligible Python files. Other languages and short snippets are not scored.",
            ]
        )
        r["limits"].append(
            "Style scores are uncalibrated. This model missed most AI examples in a test on coding exercises. Up to 200 parseable Python files are assessed. No prediction counts as line attribution."
        )
    if trace:
        r["title"] = "Reported line attribution"
        r["findings"].insert(
            0, ["Agent Trace claims", " · ".join(f"{k.upper()} {totals[k]:,}" for k in TYPES)]
        )
        r["findings"].append(
            [
                "AI-tagged share",
                f"{totals['ai']:,} of {total:,} lines ({100 * totals['ai'] / total:.2f}%). {len(attribution)} trace paths unmatched.",
            ]
        )
        r["limits"].append(
            "Attribution is supplied by the uploader. "
            + ("Revision ID matched." if revision else "Snapshot identity is unverified.")
            + " Conflicting ranges count as unknown."
        )
    else:
        r["limits"].append(
            "No line attribution supplied. Style and commit messages alone cannot measure AI authorship."
        )
    r["attribution"] = {k: totals[k] for k in TYPES}
    r["files"] = sorted(
        files,
        key=lambda f: (
            not (f["style"] and f["style"]["flag"]),
            -f["ai"],
            -f["marker"],
            -f["lines"],
            f["path"],
        ),
    )[:100]
    r["rows"] = [
        [
            f["path"],
            f"{f['language']} · {f['lines']} lines"
            + (f" · {f['ai']} AI-tagged" if trace else "")
            + (
                f" · style {f['style']['score']:.3f}" + (" (review)" if f["style"]["flag"] else "")
                if f["style"]
                else ""
            )
            + (
                " · disclosure at " + ", ".join(f"L{n}" for n in f["disclosure_lines"])
                if f["marker"]
                else ""
            ),
        ]
        for f in r["files"]
    ]
    r["limits"].append(
        "Showing up to 100 files. Exclusion rules cannot identify every dependency or generated file."
    )
    return r


def compare_versions(r, main, reference):
    """Report exact changes in selected source, never assign them to an author."""
    from hashlib import sha256

    def index(pair):
        result = {}
        is_zip = pair[0].lower().endswith(".zip")
        for path, data in sources(*pair):
            if path is None:
                continue
            try:
                content = utf8(data)
            except ValueError:
                continue
            key = path if is_zip else "Source file"
            require(key not in result, "Ambiguous source paths.")
            result[key] = (sha256(data).digest(), len(content.splitlines()))
        require(result, "No comparable source found.")
        return result

    require(
        main[0].lower().endswith(".zip") == reference[0].lower().endswith(".zip"),
        "Compare two project ZIPs or two individual source files.",
    )
    new, old = index(main), index(reference)
    added = new.keys() - old.keys()
    removed = old.keys() - new.keys()
    changed = {p for p in old.keys() & new.keys() if old[p] != new[p]}
    r["changes"] = dict(added=len(added), removed=len(removed), modified=len(changed))
    r["title"] = "Source comparison"
    r["findings"].insert(
        0,
        [
            "Compared source files",
            f"{len(changed)} modified, {len(added)} added and {len(removed)} removed.",
        ],
    )
    rows = []
    for path in sorted(changed | added | removed)[:100]:
        if path in changed:
            msg = f"Modified · {old[path][1]} → {new[path][1]} lines"
        elif path in added:
            msg = "Added"
        else:
            msg = "Removed"
        rows.append([clean(path, 200), msg])
    r["rows"] = rows + (r["rows"] if r.get("python_probe") else [])
    r["limits"].append(
        "Comparison uses exact source bytes, including whitespace. Renames may appear as removals and additions. A change does not identify its author."
    )

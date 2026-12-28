"""Read a pinned public snapshot. Never accept credentials or arbitrary download URLs."""

import json
import os
import re

import httpx

from .core import MAX_FILE, MIB, Invalid, require

SLUG = re.compile(r"[A-Za-z0-9][A-Za-z0-9-]{0,38}/[A-Za-z0-9_.-]{1,100}")
AI_CREDIT = re.compile(r"(?im)^co-authored-by:\s*[^\n]*(?:copilot|claude|codex|cursor|gemini)\b")


def read(client, url, limit):
    with client.stream("GET", url) as res:
        require(
            res.status_code == 200,
            "GitHub could not return this public repository. Check the name, quota or use a ZIP.",
        )
        data = bytearray()
        for part in res.iter_bytes(65536):
            require(
                len(data) + len(part) <= limit,
                "Repository response too large. Upload a smaller ZIP.",
            )
            data.extend(part)
        return bytes(data)


def snapshot(value, transport=None):
    slug = value.strip().removeprefix("https://github.com/").rstrip("/").removesuffix(".git")
    require(
        SLUG.fullmatch(slug) and slug.split("/")[1] not in [".", ".."],
        "Enter a public GitHub owner/repository.",
    )
    try:
        with httpx.Client(
            timeout=10,
            trust_env=False,
            proxy=None if transport else os.getenv("TRACENGINE_HTTPS_PROXY"),
            verify=os.getenv("SSL_CERT_FILE") or True,
            follow_redirects=False,
            transport=transport,
            headers={"User-Agent": "Tracengine/0.6", "Accept-Encoding": "identity"},
        ) as client:
            commits = json.loads(
                read(client, f"https://api.github.com/repos/{slug}/commits?per_page=30", 4 * MIB)
            )
            revision = commits[0]["sha"]
            require(re.fullmatch("[0-9a-f]{40}", revision), "Invalid GitHub snapshot ID.")
            n = sum(bool(AI_CREDIT.search(c["commit"]["message"])) for c in commits)
            data = read(client, f"https://codeload.github.com/{slug}/zip/{revision}", MAX_FILE)
            return (
                data,
                revision,
                f"{n} of {len(commits)} recent commits include a possible AI co-author trailer. This is a clue only.",
            )
    except (httpx.HTTPError, KeyError, IndexError, json.JSONDecodeError, TypeError) as e:
        raise Invalid("Public GitHub lookup unavailable. Upload a ZIP instead.") from e

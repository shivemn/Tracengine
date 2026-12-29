"""One bounded analysis per subprocess. Only the GitHub adapter requests network access."""

import base64
import json
import os
import sys

from .core import Invalid, require


def analyze(req):
    def pair(key):
        value = req.get(key)
        if value:
            return value[0], base64.b64decode(value[1], validate=True)

    main = pair("file")
    ref = pair("reference")
    trace = pair("trace")
    repo = req.get("repo")
    kind = req["kind"]
    require(bool(main) != bool(repo), "Provide one file or one GitHub repository.")
    require(not repo or kind == "code", "GitHub requires source mode.")
    require(not trace or kind == "code", "Trace records apply to source only.")
    if kind == "code":
        from . import source

        revision = None
        if repo:
            from .github import snapshot

            data, revision, msg = snapshot(repo)
            main = ("repo.zip", data)
        if req.get("snapshot"):
            revision, msg = req["snapshot"]
        r = source.analyze(*main, trace[1] if trace else None, revision, req.get("estimate", False))
        if ref:
            source.compare_versions(r, main, ref)
        if repo or req.get("snapshot"):
            r["findings"].insert(0, ["GitHub snapshot", revision + " · " + msg])
        return r
    if kind == "image":
        from . import images

        return images.analyze(
            *main,
            ref,
            req["threshold"],
            req["model"],
            req.get("estimate", False),
            req.get("detector", "v2"),
        )
    if kind == "document":
        from . import documents

        return documents.analyze(*main, ref)
    raise Invalid("Unsupported mode.")


def run():
    try:
        req = json.load(sys.stdin.buffer)
        if sys.platform.startswith("linux"):
            import resource

            resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
            resource.setrlimit(resource.RLIMIT_CPU, (30, 32))
            if not req["model"]:
                memory = 2 * 1024**3
                resource.setrlimit(resource.RLIMIT_AS, (memory, memory))
        return analyze(req)
    except Invalid as exc:
        return {"error": str(exc)}
    except Exception:
        if os.getenv("TRACENGINE_DEBUG") == "1":
            import traceback

            traceback.print_exc()
        return {
            "error": "Unable to process this input. Check its format, encryption and file integrity."
        }


if __name__ == "__main__":
    sys.stdout.buffer.write(json.dumps(run(), ensure_ascii=True).encode())

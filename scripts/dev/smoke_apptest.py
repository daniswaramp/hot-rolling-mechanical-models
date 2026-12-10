"""Smoke check: load the Streamlit app headlessly for both mills with streamlit.testing.v1.AppTest.

    python scripts/dev/smoke_apptest.py [REPO_ROOT] [OUT_JSON]

REPO_ROOT defaults to the checkout this file lives in; point it at another worktree to compare
two revisions. The script records, per mill: uncaught exceptions, the tab labels, a count of
rendered elements by type, and a digest of every visible text element (markdown, captions,
headers, metrics). Two revisions that render the same app produce the same JSON.
"""

import hashlib
import json
import os
import sys
import time

root = os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 else os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
out_path = sys.argv[2] if len(sys.argv) > 2 else None
entry = os.path.join(root, "app", "streamlit_app.py")

# Run like `streamlit run`: the script directory leads sys.path, the repo root is the cwd.
os.chdir(root)

from streamlit.testing.v1 import AppTest  # noqa: E402

TEXT_KINDS = ("markdown", "caption", "header", "subheader", "title", "text", "metric",
              "code", "latex", "warning", "error", "info", "success")


def _walk(block, found):
    for child in getattr(block, "children", {}).values():
        kind = getattr(child, "type", type(child).__name__)
        found.append((kind, child))
        _walk(child, found)


def summarise(at):
    found = []
    _walk(at.main, found)
    _walk(at.sidebar, found)
    counts, texts = {}, []
    for kind, node in found:
        counts[kind] = counts.get(kind, 0) + 1
        if kind in TEXT_KINDS:
            value = getattr(node, "value", None)
            if value is None:
                value = getattr(node, "body", "")
            label = getattr(node, "label", "")
            texts.append(f"{kind}|{label}|{value}")
    digest = hashlib.sha256("\n".join(texts).encode("utf-8")).hexdigest()
    return {
        "exceptions": [str(e.value)[:300] for e in at.exception],
        "tabs": [t.label for t in at.tabs],
        "element_counts": dict(sorted(counts.items())),
        "text_elements": len(texts),
        "text_digest": digest,
    }


results = {}
started = time.time()
at = AppTest.from_file(entry, default_timeout=600)
at.run()
results["Plate"] = summarise(at)
results["Plate"]["seconds"] = round(time.time() - started, 1)

started = time.time()
at.sidebar.radio[0].set_value("HRC").run()
results["HRC"] = summarise(at)
results["HRC"]["seconds"] = round(time.time() - started, 1)

text = json.dumps(results, indent=2, sort_keys=True)
print(text)
if out_path:
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write(text)

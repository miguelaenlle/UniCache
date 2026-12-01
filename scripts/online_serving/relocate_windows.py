"""Point every converted window under a folder at its own sessions.jsonl.

convert_window.py writes an absolute data_path into tasks_config.yaml, so windows that were copied
or unpacked from a shared bundle still name the folder they were made in. Run this once after
unpacking: it rewrites the data_path line of each tasks_config.yaml to the sessions.jsonl beside it.

Usage: python scripts/online_serving/relocate_windows.py <folder> [<folder> ...]
"""
import re, sys
from pathlib import Path

if len(sys.argv) < 2:
    raise SystemExit(__doc__)
for root in sys.argv[1:]:
    for cfg in sorted(Path(root).rglob("tasks_config.yaml")):
        sessions = (cfg.parent / "sessions.jsonl").resolve()
        if not sessions.is_file():
            print(f"skipped {cfg}: no sessions.jsonl beside it"); continue
        text, n = re.subn(r"(?m)^(\s*data_path:\s*).*$", lambda m: m.group(1) + str(sessions), cfg.read_text())
        cfg.write_text(text)
        print(f"{cfg}: {n} data_path line(s) -> {sessions}")

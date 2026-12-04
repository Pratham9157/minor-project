"""Turn the JSON stream log Kaggle returns (<slug>.log) into a readable run_log.txt next to it.
Usage: python scripts/kaggle_log_to_text.py   (converts every experiments/results/*/*.log)"""
import glob
import json
import os
import re

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NOISE = re.compile(r"Debugger warning|frozen modules|PYDEVD|Xfrozen_modules|Debugging will proceed|MissingIDFieldWarning|_validate\(nbdict|NbConvertApp")

for p in glob.glob(os.path.join(ROOT, "experiments", "results", "*", "*.log")):
    try:
        events = json.load(open(p, encoding="utf-8"))
    except json.JSONDecodeError:
        continue
    text = "".join(e.get("data", "") for e in events if e.get("stream_name") == "stdout")
    errs = "".join(e.get("data", "") for e in events if e.get("stream_name") == "stderr")
    errs = "\n".join(l for l in errs.splitlines() if l.strip() and not NOISE.search(l) and "%|" not in l)
    out = os.path.join(os.path.dirname(p), "run_log.txt")
    with open(out, "w", encoding="utf-8") as f:
        f.write(text)
        if errs:
            f.write("\n\n===== stderr (filtered) =====\n" + errs + "\n")
    print(os.path.relpath(out, ROOT), len(text.splitlines()), "lines")

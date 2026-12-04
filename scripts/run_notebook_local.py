"""Execute a built notebook locally and save a copy with all cell outputs.

  python scripts/run_notebook_local.py fa-03-end-to-end-pipeline

- Notebook:  notebooks/<slug>.ipynb  (built by scripts/build_kernels.py)
- Executed:  notebooks/executed/<slug>.ipynb  (+ .html for viewing in a browser)
- Outputs:   notebooks/outputs/<slug>/  (files the notebook writes; Kaggle's /kaggle/working)
- Inputs:    the earlier run outputs a notebook depends on (Kaggle's /kaggle/input), see DEPENDS below.

FA-01 / FA-02 need torch and download several GB of public data; FA-03 runs on any CPU in under a minute.
"""
import os
import sys
import time

import nbformat
from nbclient import NotebookClient

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NB = os.path.join(ROOT, "notebooks")
DEPENDS = {"fa-03-end-to-end-pipeline": os.path.join(ROOT, "experiments", "results", "fa-02-cadwalk-pathology")}


def run(slug: str, timeout: int = 7200):
    src = os.path.join(NB, f"{slug}.ipynb")
    if not os.path.exists(src):
        raise SystemExit(f"{src} not found: run python scripts/build_kernels.py first")
    out_dir = os.path.join(NB, "outputs", slug)
    os.makedirs(out_dir, exist_ok=True)
    os.environ["FA_WORK"] = out_dir
    os.environ["FA_INPUT"] = DEPENDS.get(slug, os.path.join(ROOT, "experiments", "results"))
    nb = nbformat.read(src, as_version=4)
    t = time.time()
    NotebookClient(nb, timeout=timeout, kernel_name="python3", resources={"metadata": {"path": out_dir}}).execute()
    os.makedirs(os.path.join(NB, "executed"), exist_ok=True)
    dst = os.path.join(NB, "executed", f"{slug}.ipynb")
    nbformat.write(nb, dst)
    try:
        from nbconvert import HTMLExporter
        html, _ = HTMLExporter().from_notebook_node(nb)
        open(dst.replace(".ipynb", ".html"), "w", encoding="utf-8").write(html)
    except Exception as e:  # html is a convenience only
        print("html export skipped:", e)
    print(f"executed {slug} in {time.time() - t:.0f}s -> {dst}; outputs in {out_dir}")


if __name__ == "__main__":
    for s in sys.argv[1:] or ["fa-03-end-to-end-pipeline"]:
        run(s)

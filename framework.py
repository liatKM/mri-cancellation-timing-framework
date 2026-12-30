"""Loads the analysis code and runs its cells in one shared namespace.

The files in src/ hold the code of the analysis in the order in which it runs. Each file is
divided into named cells, marked "# %% [name]", which can also be run one by one in an
editor that supports this format (VS Code, Spyder).
"""
import glob
import json
import os
import re
import time

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "src")


def load_cells():
    """{name: (file, code)} of every cell, in the order of the analysis."""
    cells = {}
    for path in sorted(glob.glob(os.path.join(SRC, "*.py"))):
        with open(path, encoding="utf-8") as f:
            parts = re.split(r"(?m)^# %% \[(\w+)\]\n", f.read())
        for name, code in zip(parts[1::2], parts[2::2]):
            assert name not in cells, f"two cells are called {name}"
            cells[name] = (os.path.basename(path), code)
    return cells


CELLS = load_cells()


def load_labels(path):
    """Labels of the source data: names of facilities, scanners, procedures and codes."""
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def new_namespace(data_dir, labels, limit=None):
    """The namespace in which the cells run, with the inputs that they need."""
    import matplotlib
    matplotlib.use("Agg")
    import pandas as pd
    pd.set_option("display.width", 220, "display.max_columns", 40)
    ns = {"__name__": "__framework__", "os": os, "json": json, "display": print,
          "DATA_DIR": data_dir, "LABELS": labels,
          # A limit on the runs of every simulation plan, only for a short check of the code
          "limit_runs": lambda runs: runs if limit is None else runs[:limit]}
    ns["run_cell"] = lambda name, edit=None: run_cell(ns, name, edit)
    return ns


def run_cell(ns, name, edit=None):
    """Run one cell. edit can change its code, or return the parsed code to run."""
    file, code = CELLS[name]
    if edit is not None:
        code = edit(code)
    exec(compile(code, f"{file} [{name}]", "exec"), ns)


def run_files(ns, prefixes, log=print):
    """Run every cell of the files whose number is in prefixes."""
    for name, (file, _) in CELLS.items():
        if file[:2] not in prefixes:
            continue
        t0 = time.time()
        print(f"\n\n######## {file} [{name}]", flush=True)
        run_cell(ns, name)
        ns["plt"].close("all") if "plt" in ns else None
        log(f"{file:32} {name:36} {time.time() - t0:8.1f} s")

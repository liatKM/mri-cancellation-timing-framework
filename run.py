"""Run the analysis, from the booking records to the tables and figures.

Steps
  models      data preparation, feature selection, models and their evaluation (src 01 to 07)
  simulation  simulation inputs, engine and all the runs                       (src 08 to 10)
  results     tables and figures of the simulation                             (src 11 and 12)
  validation  models retrained on the information available at the cut-off date
  strict      the simulation with those models

Usage
  python run.py --data data/synthetic --labels config/labels_synthetic.json --out results
  python run.py ... --steps models,simulation
  python run.py ... --limit-runs 3      only the first runs of every plan, to check the code

models, simulation and results run in one process. The simulation runs are written one by one
to the output folder. A run that stopped continues from there when it is started again.
"""
import argparse
import contextlib
import os
import subprocess
import sys
import time

import framework

STEPS = {"models": ["01", "02", "03", "04", "05", "06", "07"], "simulation": ["08", "09", "10"],
         "results": ["11", "12"], "validation": None, "strict": None}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", required=True, help="folder with bookings.xlsx")
    parser.add_argument("--labels", required=True, help="labels of the source data (json)")
    parser.add_argument("--out", default="results", help="output folder")
    parser.add_argument("--steps", default="models,simulation,results,validation,strict")
    parser.add_argument("--limit-runs", type=int, default=None)
    parser.add_argument("--workers", type=int, default=4, help="parallel processes of the step strict")
    args = parser.parse_args()
    steps = args.steps.split(",")
    if not set(steps) <= set(STEPS):
        parser.error("steps are: " + ", ".join(STEPS))
    needed = {"simulation": "models", "results": "simulation"}
    for step, before in needed.items():
        if step in steps and before not in steps:
            parser.error(f"the step {step} needs the step {before} in the same command")
    here = os.path.dirname(os.path.abspath(__file__))      # before the working folder changes
    data, labels, out = (os.path.abspath(p) for p in (args.data, args.labels, args.out))
    os.makedirs(out, exist_ok=True)

    def log(text):
        line = f"{time.strftime('%Y-%m-%d %H:%M:%S')}  {text}"
        print(line, file=sys.__stdout__, flush=True)
        with open(os.path.join(out, "run_log.txt"), "a", encoding="utf-8") as f:
            f.write(line + "\n")

    shared = [s for s in steps if STEPS[s]]
    if shared:
        ns = framework.new_namespace(data, framework.load_labels(labels), args.limit_runs)
        os.chdir(out)                                   # every output goes to the output folder
        with open("printed_results.txt", "a", encoding="utf-8") as f, contextlib.redirect_stdout(f):
            for step in shared:
                log(f"Step {step}")
                framework.run_files(ns, STEPS[step], log)
    for step, script, extra in [("validation", "cutoff_validation.py", []),
                                ("strict", "cutoff_simulation.py", ["--workers", str(args.workers)])]:
        if step in steps:
            log(f"Step {step}")
            if args.limit_runs and step == "strict":
                extra += ["--limit-runs", str(args.limit_runs)]
            subprocess.run([sys.executable, "-X", "utf8", os.path.join(here, script), "--out", out,
                            "--labels", labels] + extra, check=True)
    log("Finished")


if __name__ == "__main__":
    main()

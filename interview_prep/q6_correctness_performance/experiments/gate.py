"""Paired Q1 CPU samples + synthetic controls. --check returns a CI exit code."""
import argparse
import csv
from pathlib import Path
import numpy as np

parser = argparse.ArgumentParser()
parser.add_argument("--check",choices=["fusion","incorrect","complex","noisy"])
args = parser.parse_args()
q1 = Path(__file__).resolve().parents[2]/"q1_performance"/"experiments"
with (q1/"timings.csv").open() as stream:
    rows = [r for r in csv.DictReader(stream) if r["experiment"]=="fusion" and r["side"]=="1024"]
def timings(variant):
    by_trial = {int(r["iteration"]):float(r["us"]) for r in rows if r["variant"]==variant}
    return np.array([by_trial[i] for i in range(61)])
with (q1/"summary.csv").open() as stream:
    errors = {r["variant"]:float(r["max_abs_pair"]) for r in csv.DictReader(stream)
              if r["experiment"]=="fusion" and r["side"]=="1024"}
    correct = errors == {"staged":0.0,"fused":0.0}
baseline = timings("staged")
candidate = timings("fused")
def decide(base, opt, valid):
    if not valid:
        return "REJECT_WRONG",None
    # Bootstrap paired iteration IDs. This interval is conditional on one session.
    gains = 100*(1-opt/base)
    indexes = np.random.default_rng(42).integers(0,len(base),(4000,len(base)))
    lo,hi = np.percentile(np.median(gains[indexes],axis=1),[2.5,97.5])
    if hi < 5:
        decision="KEEP_BASELINE"
    elif lo < 5:
        decision="INCONCLUSIVE"
    elif np.quantile(opt,.95)>1.02*np.quantile(base,.95):
        decision="REJECT_TAIL"
    else:
        decision="ACCEPT"
    return decision,(lo,hi)

controls = np.full(61,100.)
for label,base,opt,valid in [
    ("fusion",baseline,candidate,correct),
    ("incorrect",baseline,candidate,np.array_equal(np.array([0.,1.]),np.array([0.,2.]))),
    ("complex",controls,controls*.99,True),
    ("noisy",controls,controls*np.tile([.85,1.06],31)[:61],True)]:
    if args.check and args.check!=label:
        continue
    decision,interval = decide(base,opt,valid)
    detail = "" if interval is None else f" paired gain interval {interval[0]:.2f}..{interval[1]:.2f}%"
    print(label,decision,detail)
    if args.check and decision!="ACCEPT":
        raise SystemExit(1)

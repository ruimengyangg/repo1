"""8 independent row sums per case. Explicit left fold/order and accumulator dtype."""
import csv
import math
import sys
from time import perf_counter_ns
import numpy as np

rng = np.random.default_rng(2025)
cases = {f"normal{n}":rng.normal(size=(8,n)) for n in (17,257,4097)}
for name,row in {
    "small":[1e-8]*256,
    "absorb":[1.]*4097,
    "cancel":[2048.,1.,-2048.],
    "range":[65504.,65504.,-65504.],
    "mixed_scale":[1024.,0.0625,-1024.]*31,
    "quantized_away":[1.+2**-12,-1.]
}.items():
    cases[name] = np.tile(row,(8,1))
writer = csv.writer(sys.stdout,lineterminator="\n")
writer.writerow("case,length,variant,max_abs,max_rel_floor_1e-6,mean_abs,rmse,pass,p50_us".split(","))
for name, x in cases.items():
    reference = np.array([math.fsum(row) for row in x])
    for label, storage, acc, reorder in [
        ("fp64",np.float64,np.float64,False), ("fp32",np.float32,np.float32,False),
        ("fp16",np.float16,np.float16,False), ("mixed",np.float16,np.float32,False),
        ("half_even_odd",np.float16,np.float16,True)]:
        a = x.astype(storage)
        if reorder:
            a = np.concatenate([a[:,::2],a[:,1::2]],axis=1)
        buffer = np.empty(a.shape,dtype=acc)
        with np.errstate(over="ignore",invalid="ignore"):
            for trial in range(-4,21):
                if trial==0:
                    samples=[]
                start = perf_counter_ns()
                np.add.accumulate(a,dtype=acc,axis=1,out=buffer)
                elapsed = (perf_counter_ns()-start)/1000
                if trial>=0:
                    samples.append(elapsed)
        error = abs(buffer[:,-1].astype(float)-reference)
        ok = np.all(np.isfinite(error) & (error <= 1e-6+1e-3*abs(reference)))
        writer.writerow([name,a.shape[1],label,error.max(),(error/np.maximum(abs(reference),1e-6)).max(),
                         error.mean(),np.sqrt(np.mean(error**2)),bool(ok),np.median(samples)])

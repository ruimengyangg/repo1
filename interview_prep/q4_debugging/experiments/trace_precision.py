"""A small graph whose decision flips. Inspect a common edge at a time."""
import numpy as np

def trace(dtype, acc):
    x = np.array([2048,1,-2048], dtype=dtype)
    return [x, x * dtype(1), np.add.accumulate(x, dtype=acc), None]

ref = trace(np.float64,np.float64)
ref[-1] = np.array([ref[-2][-1] > 0.5])
for variant, dtype, acc in [('half',np.float16,np.float16),('mixed',np.float16,np.float32)]:
    values = trace(dtype,acc)
    values[-1] = np.array([values[-2][-1] > 0.5])
    first = None
    for name, observed, expected in zip(['input','scale','prefix_sum','decision'],values,ref):
        delta = abs(observed.astype(float)-expected.astype(float))
        bad = np.flatnonzero(delta > 0.25)
        if first is None and bad.size:
            first = (name,int(bad[0]))
        print(variant,name,observed.tolist(),'max_abs',delta.max())
    print('first outside 0.25:',first)
    assert first == (('prefix_sum',1) if variant=='half' else None)

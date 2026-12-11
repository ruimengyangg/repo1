"""YOLOX horizontal center, independent scalar reference on quantized inputs."""
import csv
import sys
import numpy as np

rng = np.random.default_rng(2025)
writer = csv.writer(sys.stdout, lineterminator="\n")
writer.writerow("shape,dtype,variant,max_abs,max_rel_floor_1e-6,mean_abs,atol,rtol,pass".split(","))
for shape in [(1, 1, 1), (1, 2, 3), (2, 7, 31), (2, 13, 64)]:
    x = rng.uniform(-3, 3, shape)
    x.flat[0] = 0
    if x.size > 1:
        x.flat[1] = -1 + 2**-12  # cancellation near grid x=1
        x.flat[-1] = -2.5
    for dtype, atol, rtol in [(np.float16, 1e-5, 6e-4), (np.float32, 1e-7, 1e-7)]:
        a = x.astype(dtype)
        grid = np.arange(shape[-1], dtype=dtype)
        # x coordinate is column index, independently recovered for each point.
        ref = np.empty(shape, np.float64)
        for b, row, col in np.ndindex(shape):
            ref[b,row,col] = (float(a[b,row,col]) + col) * 8
        staged = ((a + grid) * dtype(8)).astype(dtype)
        # Algebraically equivalent reassociation with a wider working type.
        wide = a.astype(np.float64) * 8 + grid.astype(np.float64) * 8
        for name, output in [("staged", staged), ("wide_once_rounded", wide.astype(dtype))]:
            err = np.abs(output.astype(np.float64) - ref)
            ok = np.all(err <= atol + rtol * np.abs(ref))
            writer.writerow(["x".join(map(str,shape)), dtype.__name__, name, err.max(),
                             (err / np.maximum(np.abs(ref), 1e-6)).max(), err.mean(),
                             atol, rtol, bool(ok)])
            if not ok:
                raise SystemExit(1)

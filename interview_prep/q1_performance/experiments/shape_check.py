"""Isolate the horizontal coordinate expression at the inspected revision."""
for height, width in [(3, 3), (2, 3), (3, 2)]:
    cols = [col for row in range(height) for col in range(width)]
    source_expr = [pos % height for pos in range(height * width)]
    intended = [pos % width for pos in range(height * width)]
    assert cols == intended
    mismatch = [i for i, (a, b) in enumerate(zip(cols, source_expr)) if a != b]
    assert bool(mismatch) == (height != width)
    print(f"{height}x{width}: mismatches={len(mismatch)}/{len(cols)}, first={mismatch[:1]}")

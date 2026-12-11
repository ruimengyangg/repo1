"""Enumerate physical threads in rounded blocks and compare with nested loops."""
import csv
import sys

writer = csv.writer(sys.stdout, lineterminator="\n")
writer.writerow(["B","H","W","elements","masked_threads","wrong_original","wrong_corrected","max_x_error_px"])
for batch,height,width in [(1,1,1),(1,4,4),(2,5,5),(1,2,3),(1,3,2),(3,3,5),(2,7,6),(2,1,7),(3,7,1)]:
    area = height * width
    oracle = [(b,r,c) for b in range(batch) for r in range(height) for c in range(width)]
    threads = ((len(oracle)+31)//32)*32
    wrong = fixed = max_err = 0
    for tid in range(threads):
        if tid >= len(oracle):
            continue
        b,pos = divmod(tid,area)
        row = pos//width
        wrong += (b,row,pos%height) != oracle[tid]
        fixed += (b,row,pos%width) != oracle[tid]
        max_err = max(max_err,8*abs(pos%height-oracle[tid][2]))
    assert fixed == 0 and bool(wrong) == (width != height)
    writer.writerow([batch,height,width,len(oracle),threads-len(oracle),wrong,fixed,max_err])

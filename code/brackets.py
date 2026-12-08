"""Turn data/low_noise_capacity.tsv into enclosures of r sqrt(n) e_* (exact rationals, rounded outward).

The last two columns of that file are floor/ceil of 10^6 n (r e_* - C/sqrt(n)) at the two certified
endpoints, so  r sqrt(n) e_*  lies in  [C + lo/(10^6 sqrt n), C + hi/(10^6 sqrt n)].
"""
import sys
from math import floor, ceil

import mpmath as mp

mp.mp.dps = 40
C = mp.sqrt(8 / mp.pi)
path = sys.argv[1] if len(sys.argv) > 1 else "data/low_noise_capacity.tsv"
rows = [line.rstrip("\n").split("\t") for line in open(path)][1:]
print("n\tplayers\tgrid_lower_c\tgrid_upper_c\tenclosure_lower\tenclosure_upper\tsecond_lower\tsecond_upper")
for row in rows:
    n, r = int(row[0]), int(row[1])
    lo, hi = int(row[8]), int(row[9])
    a = C + mp.mpf(lo) / (10**6 * mp.sqrt(n))
    b = C + mp.mpf(hi) / (10**6 * mp.sqrt(n))
    print(n, r, row[4], row[6], "%.5f" % (floor(a * 10**5) / 10**5), "%.5f" % (ceil(b * 10**5) / 10**5),
          "%.4f" % (floor(lo / 100) / 10**4), "%.4f" % (ceil(hi / 100) / 10**4), sep="\t")
print("four_over_pi\t%.6f" % (4 / mp.pi))

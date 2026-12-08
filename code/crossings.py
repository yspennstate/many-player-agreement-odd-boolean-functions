"""Two limiting crossings quoted in the paper (mpmath, 30 digits).

1. Fixed n, r -> infinity, r(1-2e) -> c: 2^{r-1} P_f -> E cosh(c L_f), with L_f the
   first-level Fourier part of f.  Three-bit majority (L = (x1+x2+x3)/2) overtakes a
   signed coordinate where cosh(c/2)^3 = cosh(c).
2. r/n -> 1, r e sqrt(n) -> c: one bit (scaled loss c) against full majority
   (scaled loss C(2 - exp(-c^2/8)), C = sqrt(8/pi)).
"""
import mpmath as mp

mp.mp.dps = 30
three = mp.findroot(lambda c: mp.cosh(c / 2)**3 - mp.cosh(c), 2.1)
assert mp.cosh(mp.mpf(2.12) / 2)**3 < mp.cosh(2.12) and mp.cosh(mp.mpf(2.13) / 2)**3 > mp.cosh(2.13)
C = mp.sqrt(8 / mp.pi)
g = lambda c: c - C * (2 - mp.exp(-c**2 / 8))
assert g(mp.mpf(2.4)) < 0 < g(mp.mpf(2.5))
power = mp.findroot(g, 2.45)
print("three_bit_limit_crossing", mp.nstr(three, 12), sep="\t")
print("r_over_n_to_1_crossing", mp.nstr(power, 12), sep="\t")

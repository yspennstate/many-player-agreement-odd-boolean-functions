"""gamma_n = max_s U_n(s) against sqrt(n), in exact rational arithmetic, n <= 21.

U_n(s) = s/n + sum_{k=1}^{n-1} B_{n,k}(s), with Z hypergeometric (population n,
s marked, k draws), q = floor(ks/n) and
    B_{n,k}(s) = E|ks - nZ| / (2k(n-k)) = (s-q)(k-q) P[Z=q] / (k(n-k)).
Both forms are computed and required to agree.  By the identity Gamma_n = U_n,
gamma_n = max_s Gamma_n(s) is the constant of the partition corollary; the
comparison gamma_n <= sqrt(n) is decided exactly as gamma_n^2 <= n.  For odd n
the table also gives 1/b_n = 2^(n-1)/binom(n,(n+1)/2), and U_n(m) = 1/b_n is
asserted.  Columns: n, argmax s (smallest), gamma_n, gamma_n (decimal),
sqrt(n), sqrt(n) - gamma_n, 1/b_n (odd n), gamma_n - 1/b_n (odd n).
"""
from fractions import Fraction
from math import comb, sqrt


def B_abs(n, k, s):
    tot = comb(n, k)
    e = Fraction(0)
    for h in range(max(0, k - (n - s)), min(k, s) + 1):
        e += Fraction(comb(s, h) * comb(n - s, k - h), tot) * abs(k * s - n * h)
    return e / (2 * k * (n - k))


def B_closed(n, k, s):
    q = (k * s) // n
    if q < max(0, k - (n - s)) or q > min(k, s):
        return Fraction(0)
    pq = Fraction(comb(s, q) * comb(n - s, k - q), comb(n, k))
    return (s - q) * (k - q) * pq / (k * (n - k))


def U(n, s):
    a = Fraction(s, n)
    b = Fraction(0)
    for k in range(1, n):
        x, y = B_abs(n, k, s), B_closed(n, k, s)
        assert x == y, (n, k, s)
        b += x
    return a + b


def main():
    print("n\targmax_s\tgamma_n\tgamma_n_decimal\tsqrt_n\tsqrt_n_minus_gamma_n"
          "\tinverse_b_n\tgamma_n_minus_inverse_b_n")
    for n in range(1, 22):
        vals = [U(n, s) for s in range(n + 1)]
        g = max(vals)
        s_best = vals.index(g)
        assert g * g <= n, n
        assert (g * g == n) == (n == 1), n
        if n % 2:
            m = (n + 1) // 2
            inv_b = Fraction(2 ** (n - 1), comb(n, m))
            assert vals[m] == inv_b, n
            ib, diff = "%.9f" % float(inv_b), "%.9f" % float(g - inv_b)
        else:
            ib = diff = "-"
        print(n, s_best, g, "%.9f" % float(g), "%.9f" % sqrt(n),
              "%.9f" % (sqrt(n) - float(g)), ib, diff, sep="\t")
    # The analytic bound used for n >= 22: 1 + (pi/4) sqrt(n) <= sqrt(n)
    # iff sqrt(n) >= 1/(1 - pi/4) = 4.659..., i.e. n >= 22.
    assert sqrt(21) < 1 / (1 - 3.141592653589793 / 4) < sqrt(22)


if __name__ == "__main__":
    main()

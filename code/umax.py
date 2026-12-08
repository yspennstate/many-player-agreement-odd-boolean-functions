"""How fast does max_s U_n(s) approach U_n(m) = 1/b_n?  (double precision)

U_n(s) = s/n + sum_{k=1}^{n-1} (s-q)(k-q) P(Z=q) / (k(n-k)),  q = floor(ks/n),
with Z hypergeometric (population n, s marked, k draws).  For n <= 8191 every s is
scanned; for n = 65535 the scan is restricted to |s - m| <= 4 sqrt(n).
Columns: n, argmax s - m, max_s U_n(s) - U_n(m), U_n(m) - 1/b_n (should be ~0).
"""
import math

import numpy as np


def table(n):
    return np.array([math.lgamma(i + 1) for i in range(n + 1)])


def capacity(n, s, lf, k):
    q = (k * s) // n
    logp = (lf[s] - lf[q] - lf[s - q] + lf[n - s] - lf[k - q] - lf[n - s - k + q]
            - (lf[n] - lf[k] - lf[n - k]))
    terms = (s - q) * (k - q) * np.exp(logp) / (k * (n - k))
    return s / n + terms.sum()


def main():
    print("n\targmax_minus_m\tmax_minus_U_m\tU_m_minus_inverse_b")
    for n in (255, 1023, 2047, 8191, 65535):
        lf = table(n)
        k = np.arange(1, n, dtype=np.int64)
        m = (n + 1) // 2
        if n <= 8191:
            candidates = range(0, n + 1)
        else:
            w = int(4 * math.sqrt(n))
            candidates = range(m - w, m + w + 1)
        values = {s: capacity(n, s, lf, k) for s in candidates}
        best = max(values, key=values.get)
        inv_b = math.exp((n - 1) * math.log(2) - (lf[n] - lf[m] - lf[n - m]))
        print(n, best - m, "%.4f" % (values[best] - values[m]),
              "%.1e" % (values[m] - inv_b), sep="\t")


if __name__ == "__main__":
    main()

"""Five-bit check of the eleven-player clause of Mossel and O'Donnell's Fact 5.1.

Enumerates the odd (antisymmetric) left-monotone functions on five bits from scratch,
forms their exact agreement polynomials in the flip probability e for k = 10 and k = 11
players, and finds the best function on every interval of (0, 1/2) between consecutive
real roots of the pairwise differences, using exact rational root isolation (SymPy).
It also evaluates all seven functions exactly at k = 11, e = 1/6.
"""
from fractions import Fraction
from itertools import combinations

import sympy as sp

N = 5
SIZE = 1 << N
e = sp.Symbol("e")


def bits(x):
    return [(x >> (N - 1 - i)) & 1 for i in range(N)]   # coordinate 1 first


def left_leq(x, y):
    """x precedes y in the left order: every prefix sum of x is at most that of y."""
    a = b = 0
    for u, v in zip(bits(x), bits(y)):
        a += u
        b += v
        if a > b:
            return False
    return True


ORDER = [(x, y) for x in range(SIZE) for y in range(SIZE) if x != y and left_leq(x, y)]


def odd_left_monotone():
    """All f: {0,1}^5 -> {0,1} with f(complement x) = 1 - f(x), increasing in the left order."""
    reps = [x for x in range(SIZE) if x < (SIZE - 1 - x)]
    found = []
    for mask in range(1 << len(reps)):
        f = [0] * SIZE
        for j, x in enumerate(reps):
            v = (mask >> j) & 1
            f[x] = v
            f[SIZE - 1 - x] = 1 - v
        if all(f[x] <= f[y] for x, y in ORDER):
            found.append(tuple(f))
    return found


def threshold(weights, theta):
    return tuple(int(sum(w * b for w, b in zip(weights, bits(x))) >= theta) for x in range(SIZE))


NAMED = {
    "MAJ1": threshold((1, 0, 0, 0, 0), 1),
    "MAJ3": threshold((1, 1, 1, 0, 0), 2),
    "MAJ5": threshold((1, 1, 1, 1, 1), 3),
    "T1": threshold((3, 1, 1, 1, 1), 4),
    "T2": threshold((2, 1, 1, 1, 0), 3),
    "T3": threshold((3, 2, 2, 1, 1), 5),
    "T4": threshold((4, 3, 2, 2, 2), 7),
}


def agreement(f, k, eps):
    """P_k(f; eps) = 2^-n sum_x [p_x^k + (1 - p_x)^k], p_x = Pr[f(y) = 1 | x]."""
    total = 0
    for x in range(SIZE):
        p = 0
        for y in range(SIZE):
            if f[y]:
                d = bin(x ^ y).count("1")
                p += eps**d * (1 - eps)**(N - d)
        total += p**k + (1 - p)**k
    if isinstance(total, sp.Poly):
        return total.to_field().mul_ground(sp.Rational(1, SIZE))
    return total / SIZE


def phases(k):
    polys = {name: agreement(f, k, sp.Poly(e, e)) for name, f in NAMED.items()}
    names = list(polys)
    gaps = []
    for a, b in combinations(names, 2):
        g = (polys[a] - polys[b])
        g = g.clear_denoms(convert=True)[1]
        if not g.is_zero:
            gaps.append(g)
    roots = sp.polys.polytools.intervals(gaps, inf=0, sup=sp.Rational(1, 2),
                                         eps=sp.Rational(1, 10**9), strict=True)
    ends = sorted({iv for (iv, _) in roots})
    for (a, b), (c, d) in zip(ends, ends[1:]):
        assert b < c, "root enclosures overlap"
    sequence = []
    for (a, b), (c, d) in zip(ends, ends[1:]):
        x = (b + c) / 2
        values = {n: polys[n].eval(x) for n in names}
        best = max(values, key=values.get)
        assert sum(1 for v in values.values() if v == values[best]) == 1
        if not sequence or sequence[-1][0] != best:
            sequence.append((best, a, b))
    return sequence


def main():
    found = odd_left_monotone()
    assert len(found) == 7 and set(found) == set(NAMED.values())
    print("odd_left_monotone_count\t5\t7")
    for k in (10, 11):
        seq = phases(k)
        print("phases\t%d\t%s" % (k, ",".join(name for name, _, _ in seq)))
        for (name, _, _), (nxt, a, b) in zip(seq, seq[1:]):
            print("transition\t%d\t%s->%s\t%s\t%s\t%.9f" % (k, name, nxt, a, b, float((a + b) / 2)))
    sixth = Fraction(1, 6)
    vals = {name: agreement(f, 11, sixth) for name, f in NAMED.items()}
    for name in NAMED:
        print("k11_e1/6\t%s\t%.10f" % (name, float(vals[name])))
    assert max(vals, key=vals.get) == "MAJ5"
    gap = vals["MAJ5"] - vals["MAJ3"]
    assert gap == Fraction(14122648246501861960392455, 13054193885589584050623873024)
    print("k11_e1/6_gap_MAJ5_minus_MAJ3\t%s" % gap)


if __name__ == "__main__":
    main()

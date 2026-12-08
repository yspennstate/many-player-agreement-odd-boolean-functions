"""Exact permutation bounds and interval certificates for odd agreement functions."""
from fractions import Fraction
from math import comb

from flint import arb, ctx


def as_ball(value):
    return arb(value.numerator) / value.denominator


def capacity_table(n):
    """Sum the positive part of each centered hypergeometric layer."""
    weights = [k * (n - k) * comb(n, k) for k in range(1, n)]
    rows = []
    for s in range(n + 1):
        bound = Fraction(s, n)
        for k, weight in enumerate(weights, 1):
            h = (k * s) // n
            numerator = (s - h) * (k - h) * comb(s, h) * comb(n - s, k - h)
            bound += Fraction(numerator, weight)
        rows.append(bound)
    return rows


def direct_capacity(n, s):
    """Collect the incoming and outgoing permutation terms at each cube vertex."""
    sensitive = (1 << s) - 1
    total = Fraction()
    for mask in range(1 << n):
        k = bin(mask).count("1")
        h = bin(mask & sensitive).count("1")
        incoming = Fraction(h, n * comb(n - 1, k - 1)) if k else 0
        outgoing = Fraction(s - h, n * comb(n - 1, k)) if k < n else 0
        total += abs(outgoing - incoming) / 2
    return total


def loss(p, r):
    return 1 - (1 - p) ** r - p ** r


def certificate(n, r, c, caps):
    """A positive margin proves that every odd noncoordinate loses at this rate."""
    e = as_ball(c) / (r * arb(n).sqrt())
    normalizer = loss(e, r)
    assert 0 < e * n and e * n < 1
    margins = [(loss(e * s, r) - 2 * r * e**2 * s * (s - 1)) / normalizer
               - as_ball(caps[s]) for s in range(2, n + 1)]
    return min(int((v * 10**6).lower().floor().unique_fmpz()) for v in margins)


def majority_upper_loss(n, r, c):
    """Bound loss from above by its sensitivity approximation plus Taylor error."""
    e = as_ball(c) / (r * arb(n).sqrt())
    m = (n + 1) // 2
    b = arb(comb(n, m)) / (1 << (n - 1))
    return (loss(e, r) - b * (loss(m * e, r) + 2 * r * e**2 * m * (m - 1))) * arb(n).sqrt()


def main():
    ctx.prec = 192
    print("n\tplayers\tmax_capacity_s\tmax_capacity\tc_single\tsingle_margin_floor_1e6\tc_majority\tscaled_majority_advantage_floor_1e6\tsecond_term_lower_1e6\tsecond_term_upper_1e6")
    for n in (3, 7, 15, 31, 63, 127, 255):
        caps = capacity_table(n)
        if n <= 15:
            assert caps == [direct_capacity(n, s) for s in range(n + 1)]
        m = (n + 1) // 2
        assert caps[0] == 0 and caps[1] == 1
        assert caps[m] == Fraction(1 << (n - 1), comb(n, m))
        r = 10**5 * n**2
        # Locate two certified points on a grid. This does not assume monotonicity.
        grid = [Fraction(j, 100) for j in range(60, 350)]
        def find_positive(grid, score):
            lo, hi = 0, len(grid) - 1
            assert score(grid[lo]) > 0
            while hi - lo > 1:
                mid = (lo + hi) // 2
                if score(grid[mid]) > 0:
                    lo = mid
                else:
                    hi = mid
            return grid[lo], score(grid[lo])
        c_single, margin = find_positive(grid, lambda c: certificate(n, r, c, caps))
        def majority_score(c):
            lower = majority_upper_loss(n, r, c)
            return int((lower * 10**6).lower().floor().unique_fmpz())
        c_majority, advantage = find_positive(grid[::-1], majority_score)
        # Refine the bracket with witnessed signs at the retained endpoints.
        left, right = c_single, c_majority
        for _ in range(14):
            mid = (left + right) / 2
            if certificate(n, r, mid, caps) > 0:
                left = mid
            else:
                right = mid
        certified_left = left
        left, right = c_single, c_majority
        for _ in range(14):
            mid = (left + right) / 2
            if majority_score(mid) > 0:
                right = mid
            else:
                left = mid
        certified_right = right
        constant = (8 / arb.pi()).sqrt()
        def second_term(c):
            return arb(n).sqrt() * (as_ball(c) - constant) * 10**6
        lower = int(second_term(certified_left).lower().floor().unique_fmpz())
        upper = int(second_term(certified_right).upper().ceil().unique_fmpz())
        index = max(range(n + 1), key=caps.__getitem__)
        print(n, r, index, f"{float(caps[index]):.9f}", float(c_single), margin,
              float(c_majority), advantage, lower, upper, sep="\t")


if __name__ == "__main__":
    main()

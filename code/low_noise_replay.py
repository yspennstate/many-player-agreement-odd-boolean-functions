"""Independent cube and Hamming shell checks of the low-noise proof."""
from fractions import Fraction
from itertools import combinations
from math import comb, factorial
from random import Random

from flint import arb, ctx


def pop(x):
    return bin(x).count("1")


def cube_checks(n, functions):
    size = 1 << n
    # A common denominator for the inverse cube Laplacian in the Walsh basis.
    scale = size * factorial(n)
    kernel = []
    for x in range(size):
        kernel.append(sum((1 if pop(a & x) % 2 == 0 else -1) * (factorial(n) // pop(a))
                          for a in range(1, size)))
    # Use an integer bit-flip channel with rate 1/b and r players.
    b, r = 5 * n + 1, 7
    denom = b**n
    dist_weight = [(b - 1) ** (n - k) for k in range(n + 1)]
    weights = [[dist_weight[pop(x ^ y)] for y in range(size)] for x in range(size)]
    count = 0
    for positives in functions:
        f = [1 if x in positives else -1 for x in range(size)]
        assert sum(f) == 0
        g = [sum(kernel[x ^ y] * f[y] for y in range(size)) for x in range(size)]
        sum_flux = sum_errors = factorial_moment = predicted_loss = true_loss = 0
        for x in range(size):
            neighbors = [x ^ (1 << i) for i in range(n) if f[x ^ (1 << i)] != f[x]]
            s = len(neighbors)
            twice_flux = f[x] * sum(g[x] - g[y] for y in neighbors)
            assert 2 * twice_flux <= (4 * s - 2 * (s // 2)) * scale
            sum_flux += twice_flux
            actual = sum(w for w, fy in zip(weights[x], f) if fy != f[x])
            predicted = s * (denom // b)
            sum_errors += abs(predicted - actual)
            factorial_moment += s * (s - 1)
            true_loss += denom**r - (denom - actual)**r - actual**r
            predicted_loss += denom**r - (denom - predicted)**r - predicted**r
        assert sum_flux == 2 * scale * size
        assert sum_errors * b**2 <= 2 * denom * factorial_moment
        assert abs(true_loss - predicted_loss) * b**2 <= 2*r*denom**r*factorial_moment
        count += 1
    return count


def sampled(n):
    size = 1 << n
    rng = Random(902104 + n)
    yield {x for x in range(size) if pop(x) > n // 2}
    for _ in range(48):
        yield {x if rng.randrange(2) else size - 1 - x for x in range(size // 2)}
    for _ in range(48):
        yield set(rng.sample(range(size), size // 2))


def finite_majority_loss(n, r, c):
    """Bracket each conditional error by retaining only zero through four flips."""
    e = (arb(c.numerator) / c.denominator) / (arb(n).sqrt() * r)
    cap = min(n, 4)
    tail = comb(n, cap + 1) * e**(cap + 1) if cap < n else arb(0)
    shell = [e**j * (1 - e)**(n - j) for j in range(cap + 1)]
    low, high = arb(0), arb(0)
    for positive in range((n + 1) // 2, n + 1):
        p = arb(0)
        for lost in range(min(cap, positive) + 1):
            for gained in range(min(cap - lost, n - positive) + 1):
                if positive - lost + gained <= n // 2:
                    p += comb(positive, lost) * comb(n - positive, gained) * shell[lost + gained]
        q = p + tail
        assert 2 * q < 1
        weight = arb(comb(n, positive)) / (1 << (n - 1))
        low += weight * (1 - (1 - p)**r - p**r)
        high += weight * (1 - (1 - q)**r - q**r)
    single = 1 - (1 - e)**r - e**r
    return arb(n).sqrt() * (single - high), arb(n).sqrt() * (single - low)


def main():
    ctx.prec = 192
    print("check\tdimension\tcases_or_scaled_noise\tvalue")
    for n in (2, 3, 4):
        inputs = map(set, combinations(range(1 << n), 1 << (n - 1)))
        print("all_balanced", n, cube_checks(n, inputs), "pass", sep="\t")
    for n in (5, 7):
        print("sampled_balanced", n, cube_checks(n, sampled(n)), "pass", sep="\t")
    # Fresh parameters as well as the majority-winning points in the certificate.
    for n, c in ((3, "1.91"), (7, "1.93"), (15, "1.89"), (31, "1.82"),
                 (63, "1.76"), (127, "1.71"), (255, "1.68"),
                 (65, "1.4"), (99, "1.9"), (321, "1.75")):
        lo, hi = finite_majority_loss(n, 10**5 * n**2, Fraction(c))
        if c == "1.4":
            assert hi < 0
        else:
            assert lo > 0
        lower = int((lo * 10**6).lower().floor().unique_fmpz())
        upper = int((hi * 10**6).upper().ceil().unique_fmpz())
        print("scaled_majority_advantage_times_1e6", n, c, f"[{lower},{upper}]", sep="\t")


if __name__ == "__main__":
    main()

"""Enclose majority's scaled disagreement in four simultaneous limits."""
from fractions import Fraction
from math import comb, factorial

from flint import arb, ctx


def binomial_mass(n, k):
    return ((arb(n + 1).lgamma() - arb(k + 1).lgamma() -
             arb(n - k + 1).lgamma() - n * arb(2).log()).exp())


def joint_flips(k, h, e, depth, cap):
    shell = [e**i * (1 - e)**(k-i) for i in range(cap + 1)]
    lower = sum(comb(h, d) * comb(k-h, g) * shell[d+g]
                for d in range(cap + 1) for g in range(cap - d + 1)
                if d - g >= depth)
    return lower, lower + comb(k, cap + 1) * e**(cap + 1)


def binomial_prefix(k, e, cap):
    masses = [(1 - e)**k]
    for j in range(cap):
        masses.append(masses[-1] * (k - j) * e / ((j + 1) * (1 - e)))
    return masses


def condition_on_gains(k, h, e, depth, cap):
    # The loss count can be arbitrarily large in this evaluation.
    gains = binomial_prefix(k-h, e, cap)
    losses = binomial_prefix(h, e, depth + cap)
    tail = 1 - sum(losses[:depth])
    result = arb(0)
    for g in range(cap + 1):
        result += gains[g] * tail
        tail -= losses[depth + g]
    return result, result + comb(k-h, cap + 1) * e**(cap + 1)


def envelope(n, k, r, e, method, cap):
    scale = arb(n).sqrt()
    middle = (k + 1) // 2
    central_mass = 2 * binomial_mass(k, middle)
    weight = central_mass
    low = arb(0)
    high = arb(0)
    for depth in range(1, cap + 1):
        h = middle + depth - 1
        if method == condition_on_gains:
            weight = 2 * binomial_mass(k, h)
        p, q = method(k, h, e, depth, cap)
        # The probability is nonnegative even if a cancellation encloses zero.
        if not p > 0:
            p = arb(0)
        assert q < arb(1)/2
        low += weight * (1 - (1 - p)**r - p**r)
        high += weight * (1 - (1 - q)**r - q**r)
        weight *= arb(k - h) / (h + 1)
    tail = r * (k * e)**(cap + 1) * (k * e).exp() / factorial(cap + 1)
    return scale * low, scale * (high + central_mass * tail)


def main():
    ctx.prec = 320
    c = arb(49) / 20
    constant = (8 / arb.pi()).sqrt()
    crossing = lambda z: constant * (2 - (-z*z/8).exp()) - z
    assert crossing(arb(12)/5) > 0 and crossing(arb(5)/2) < 0
    print("dimension\tplayer_exponent\tsupport\tc\tscaled_loss_lower_1e6\tscaled_loss_upper_1e6\tlimiting_value")
    for bits in (24, 48, 72):
        n = (1 << bits) + 1
        for a in map(Fraction, ("4/3", "1", "5/6", "3/4")):
            r = 1 << (bits * a.numerator // a.denominator)
            e = c / (r * arb(n).sqrt())
            for divisor in (1, 4):
                k = (1 << bits) // divisor + 1
                first = envelope(n, k, r, e, joint_flips, 12)
                second = envelope(n, k, r, e, condition_on_gains, 15)
                lower = max(bounds[0].lower() for bounds in (first, second))
                upper = min(bounds[1].upper() for bounds in (first, second))
                assert lower <= upper
                h = a / (a - Fraction(1, 2))
                theta = arb(1) / divisor
                if h.denominator == 1:
                    j = int(h)
                    u = (c * theta / 2)**j / factorial(j)
                    layers = j - (-u).exp()
                else:
                    layers = int(h)
                limit = constant * layers / theta.sqrt()
                lo = int((lower*10**6).lower().floor().unique_fmpz())
                hi = int((upper*10**6).upper().ceil().unique_fmpz())
                assert 0 < lo <= hi < lo + 100
                print(n, a, k, "2.45", lo, hi, f"{float(limit):.9f}", sep="\t")


if __name__ == "__main__":
    main()

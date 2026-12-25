"""Numerical cross-check of Theorems 3.4 and 3.6 on 300 random clouds.
Adapted from Claude's estimates.py. Requires NumPy and SciPy.
This solves the whole finite Markov chain in floating point.
"""
from math import exp, log, cosh
import numpy as np
from scipy.linalg import expm

rng = np.random.default_rng(1)


def survival(n, clocks, u, t):
    """Mean count by the full Markov chain on subsets, divided by u n."""
    L = np.zeros((2**n, 2**n))
    for e, D, r in clocks:
        for m in range(2**n):
            if m & e == e:
                L[m, m] -= r
                L[m, m & ~D] += r
    p = np.array([u**m.bit_count()*(1-u)**(n-m.bit_count()) for m in range(2**n)])
    q = p@expm(L*t)
    return sum(q[m]*m.bit_count() for m in range(2**n))/(u*n)


# 1. Theorem 3.5 on random clouds of 5 atoms, solving the Markov chain.
tested = 0
for _ in range(300):
    n, clocks, out = 5, [], np.zeros(5)
    B = 0
    for a in range(n):
        if rng.random() < .5:
            r = rng.exponential()
            clocks.append((1 << a, 1 << a, r))
            out[a] += r
        for b in range(a):
            for D in ((a,), (b,), (a, b)):
                if rng.random() < .3:
                    r = rng.exponential()
                    clocks.append(((1 << a)|(1 << b), sum(1 << c for c in D), r))
                    for c in D:
                        out[c] += r
                    B += len(D)*r/n
    if B == 0:
        continue
    tested += 1
    x = rng.uniform(.02, 4/7)
    t = x/out.max()
    d = [(1-survival(n, clocks, u, t))/t for u in (1, .5, .25)]
    C, R = d[0]-3*d[1]+2*d[2], -2*d[0]+10*d[1]-8*d[2]
    assert C <= 1e-9 and d[0] > d[1] > d[2]
    assert (1-7*x*x/8)*exp(-x)*(1-exp(-x))/x*B <= R+1e-9 and R <= B+1e-9

    # Early and late measurements. A contrast of either sign is informative.
    for y in (x, 1.21, 2.75, 4., 12.):
        t = y/out.max()
        psi = 1 - log(cosh(y))/y
        d1 = (1-survival(n, clocks, 1., t))/t
        for v in (.25, .5):
            delta = d1 - (1-survival(n, clocks, v, t))/t
            assert -v*B-1e-10 <= delta <= B+1e-10
            if psi >= v:
                assert delta >= exp(-y)*(psi-v)*B-1e-10

print('All numerical checks passed on', tested, 'clouds with active pairs.')

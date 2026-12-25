"""Finite-grid certificate for resonant retention in the F = 11 manifold.

Run python3 pulse.py for the integer proof. No external dependencies.
--conditioning adds descriptive rectangular SVDs with NumPy.
--grid prints certified bounds on Q_H at each pulse setting.

Rows use s=k/8 and columns index the 78 unordered pairs in lexicographic
order. Off-diagonal columns have no factor of two. The input coefficient
norm is Euclidean, and the output data norm is root mean square.
"""
from argparse import ArgumentParser
from fractions import Fraction as Q
from itertools import combinations_with_replacement
from math import factorial

N = 384
PAIRS = list(combinations_with_replacement(range(12), 2))
POS = {(3, 4), (5, 5), (1, 8), (6, 7), (0, 10), (2, 11), (7, 9)}
NEG = {(0, 5), (1, 7), (4, 7), (2, 9), (6, 8), (5, 10), (3, 11)}
H = [int(e in POS)-int(e in NEG) for e in PAIRS]
RAD = [121-i*i for i in range(12)]
C = 1 << 80                      # cosine scale
D = 1 << 40                      # matrix scale
STEPS = 10
DEN = (8 * (1 << STEPS))**2       # squared reduced angle = k^2 RAD[i] / DEN
COEF = [factorial(24)//factorial(2*j) * DEN**(12-j) for j in range(13)]


def check(ok, message):
    if not ok:
        raise ArithmeticError(message)


def squarefree_part(n):
    """Factor n as a square times a squarefree number by direct division."""
    a, d = 1, 2
    while d*d <= n:
        while n % (d*d) == 0:
            n //= d*d
            a *= d
        d += 1
    return a, n


def check_frequencies():
    parts = [squarefree_part(n) for n in RAD[:-1]]
    roots = [r for a, r in parts]
    check(roots == [1, 30, 13, 7, 105, 6, 85, 2, 57, 10, 21],
          'unexpected squarefree parts')
    check(len(set(roots)) == 11 and RAD[-1] == 0 and
          all(a*a*r == n and all(r % (d*d) for d in range(2, r+1))
              for (a, r), n in zip(parts, RAD)), 'frequency factorization')
    # Rational independence of distinct squarefree radicals permits
    # representing each frequency by its coefficients on those radicals.
    vec = [tuple(a*int(q == r) for q in roots) for a, r in parts]
    vec.append((0,)*11)
    freq = set()
    for i, j in PAIRS:
        for sign in (-1, 1):
            freq.add(tuple(x+sign*y for x, y in zip(vec[i], vec[j])))
    check(len(freq) == 133, 'incorrect frequency count')
    print('Squarefree parts:', ' '.join(map(str, roots)), 'and a dark class.')
    print('Distinct frequencies including zero:', len(freq))


def nearest(x, y):
    """Nearest integer to x/y for positive y, ties toward +infinity."""
    return (2*x+y)//(2*y)


def cosine(k, r):
    """Approximate C cos(k sqrt(r)/8) using only integer operations."""
    x = k*k*r
    check(0 <= x < DEN, 'argument reduction')
    # Exact Taylor polynomial through degree 24, evaluated by Horner.
    p = COEF[-1]
    for j in range(11, -1, -1):
        p = COEF[j] - x*p
    a = min(C, max(-C, nearest(C*p, COEF[0])))
    for _ in range(STEPS):
        a = min(C, max(-C, nearest(2*a*a-C*C, C)))
    return a


def cosine_error():
    # The omitted term has absolute value at most 1/26!.
    # Clipping to [-1,1] cannot increase the distance to the true cosine.
    e = Q(1, factorial(26)) + Q(1, 2*C)
    for _ in range(STEPS):
        e = 4*e + Q(1, 2*C)
    return e


def pulse_matrix():
    """Return rounded 40-bit rows and higher precision numerators for Q_H."""
    check(len(PAIRS) == 78 and sum(map(abs, H)) == 14, 'pair convention')
    B, trace = [], []
    for k in range(N):
        w = [C+cosine(k, r) for r in RAD]  # divide by 2C for probabilities
        v = [w[i]*w[j] for i, j in PAIRS]
        B.append([nearest(D*x, 4*C*C) for x in v])
        trace.append(sum(h*x for h, x in zip(H, v)))
    return B, trace


def interval(q, e, digits=15):
    """Outward rounded decimal interval."""
    scale = 10**digits
    low = (q-e)*scale
    high = (q+e)*scale
    a = low.numerator//low.denominator
    b = -((-high.numerator)//high.denominator)

    def dec(n):
        m, r = divmod(abs(n), scale)
        return ('-' if n < 0 else '') + f'{m}.{r:0{digits}d}'
    return '[' + dec(a) + ', ' + dec(b) + ']'


def check_extrema(trace, show_grid):
    # Using pre-rounding products here retains more digits than the
    # separate 40-bit certificate for the least singular value.
    values = [Q(x, 4*C*C) for x in trace]
    err = 14*cosine_error()
    least, best = min(range(N), key=values.__getitem__), max(range(N), key=values.__getitem__)
    check((least, best) == (365, 74), 'unexpected extremizers')
    for k, q in enumerate(values):
        if show_grid:
            print(f'k={k:3d}', interval(q, err))
        if k != least:
            check(q-values[least] > 2*err, 'minimum separation')
        if k != best:
            check(values[best]-abs(q) > 2*err, 'absolute maximum separation')
    for label, k in [('Minimum', least), ('Maximum and maximum modulus', best)]:
        print(f'{label} of Q_H at k={k}, s={Q(k, 8)}:', interval(values[k], err))


def bareiss_positive(A):
    """Check all leading minors by symmetric fraction-free elimination."""
    prev = 1
    for j, row in enumerate(A):
        pivot = row[j]
        check(pivot > 0, f'nonpositive leading minor of size {j+1}')
        for i in range(j+1, len(A)):
            r, off = A[i], row[i]
            for k in range(i, len(A)):
                v, rem = divmod(pivot*r[k]-off*row[k], prev)
                check(rem == 0, 'inexact Bareiss division')
                r[k] = v
        prev = pivot
    print('Positive leading principal minors:', len(A))
    print('Final integer determinant bit length:', prev.bit_length())


def certify(B):
    # Each w has error at most e/2 and lies in [0,1], so each product
    # has error at most e before rounding to the final 40-bit matrix.
    delta = cosine_error() + Q(1, 2*D)
    check(delta < Q(1, 10**12), 'entrywise error bound')
    cols = list(zip(*B))
    A = [[0]*len(cols) for _ in cols]
    for i, u in enumerate(cols):
        for j in range(i, len(cols)):
            A[i][j] = 269**2 * sum(x*y for x, y in zip(u, cols[j]))
        A[i][i] -= 100*N*D**2
    bareiss_positive(A)
    # sigma_min(B/(D sqrt(N))) > 10/269. Frobenius perturbation of
    # M/sqrt(N) is at most sqrt(78) delta, which is less than 9 delta.
    check(Q(10, 269)-9*delta > Q(1, 27), 'perturbation bound')
    print('Certified inverse norm (RMS to Euclidean) below 27.')


def conditioning():
    """Optional floating point comparison, not used in the proof."""
    import numpy as np
    times = np.arange(512)/8
    w = (1 + np.cos(times[:, None]*np.sqrt(RAD)))/2
    M = np.column_stack([w[:, i]*w[:, j] for i, j in PAIRS])
    print('N  largest singular value  least singular value  inverse norm')
    for n in (133, 192, 256, 320, 384, 512):
        s = np.linalg.svd(M[:n]/np.sqrt(n), compute_uv=False)
        print(f'{n:3d} {s[0]:21.12f} {s[-1]:21.12f} {1/s[-1]:17.9f}')


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--grid', action='store_true', help='show all 384 Q_H intervals')
    parser.add_argument('--conditioning', action='store_true', help='show NumPy SVD estimates')
    args = parser.parse_args()
    check_frequencies()
    B, trace = pulse_matrix()
    check_extrema(trace, args.grid)
    certify(B)
    if args.conditioning:
        conditioning()

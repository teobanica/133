"""Support certificates of Theorem 8.4. Python 3.10+, standard library.

Adapted from Claude's verifier for 195 areas at 37.123451433.
The first 4 entries of each row are the two omitted intervals in units
of 10^-9. The 546 entries after them are a 78 x 7 matrix in units of
10^-15, row by row. One row omits the last 10^-9 of the domain as well
as its mandatory window. It gives the extra point at the shorter cutoff.
All other rows are valid on the longer domain. The proof uses a strict
uniform margin, so endpoints of the tested intervals follow by continuity.
"""
import csv
from fractions import Fraction as Q
from itertools import combinations_with_replacement
from math import comb, factorial, lcm
from multiprocessing import Pool
from pathlib import Path

SHORT, U = 37123451454, 37123451455                  # unit 10^-9
R = 10**9//32                    # radius of the initial intervals
N = 22                           # degree
K, M, S = 1 << 130, 1 << 90, 10**15
SUB = 1 << 44                    # subdivision unit, 10^-9/SUB
PAIRS = list(combinations_with_replacement(range(12), 2))
CENTERS = list(range(R, U-R, 2*R))+[U-R]


def check(ok, label):
    if not ok:
        raise ArithmeticError(label)


def near(a, b):
    return (2*a+b)//(2*b)


def cosine(d, t):
    """cos(sqrt(d) t/10^9) and its derivative, unit 1/K, by 10 doublings."""
    num, den = t, 10**9*1024
    x = Q(num*num*d, den*den)
    check(0 <= x < 1, 'reduced angle')
    c = v = Q(0)
    for i in range(20, -1, -1):
        c = Q(1, factorial(2*i))-x*c
    for i in range(19, -1, -1):
        v = Q(1, factorial(2*i+1))-x*v
    v *= -Q(d*num, den)
    c, v = near(K*c.numerator, c.denominator), near(K*v.numerator, v.denominator)
    for _ in range(10):
        c, v = near(2*c*c-K*K, K), near(2*c*v, K)
    return c, v


def taylor(t):
    """f_k/(k! 32^k) for the 78 products w_i w_j at the center t, unit 1/M."""
    w = []
    for i in range(12):
        d = 121-i*i
        c, v = cosine(d, t)
        a = [c, v]
        for _ in range(2, N+1):
            a.append(-d*a[-2])
        a[0] += K
        w.append(a)              # unit 1/(2K), derivatives
    out = []
    for i, j in PAIRS:
        a, b = w[i], w[j]
        out.append([near(M*sum(comb(k, p)*a[p]*b[k-p] for p in range(k+1)),
                         4*K*K*factorial(k)*32**k) for k in range(N+1)])
    return out


LCM = lcm(*(comb(N, i) for i in range(N+1)))
BASIS = [[LCM//comb(N, i)*sum((-1)**(k-p)*comb(k, p)*comb(N-k, i-p)
                              for p in range(max(0, i-N+k), min(i, k)+1))
          for k in range(N+1)] for i in range(N+1)]


def positive(a, lo, hi, skips, depth=0):
    """Is the polynomial > 0 on [lo,hi], outside the skipped intervals?"""
    if min(a) > 0 or any(x <= lo and hi <= y for x, y in skips):
        return depth
    check(depth < 44, 'subdivision')
    left, right = [], []
    for k in range(N+1):
        left.append(a[0] << (N-k))
        right.append(a[-1] << (N-k))
        a = [p+q for p, q in zip(a, a[1:])]
    mid = (lo+hi)//2
    return max(positive(left, lo, mid, skips, depth+1),
               positive(right[::-1], mid, hi, skips, depth+1))


def tables():
    with open(Path(__file__).resolve().parent/'areas.csv') as f:
        rows = [[int(x) for x in r] for r in csv.reader(f)]
    check(all(len(r) == 4+546 for r in rows), 'format')
    return [((r[0], r[1]), (r[2], r[3]), r[4:]) for r in rows]


DATA = [([(a*SUB, b*SUB) for a, b in (x, y) if a < b],
         [z[k::7] for k in range(7)], sum(v*v for v in z)) for x, y, z in tables()]
CUT = 10**13                     # the margin is 10^-13


def center(t):
    f = list(zip(*taylor(t)))
    lo, hi, deep = (t-R)*SUB, (t+R)*SUB, 0
    for skips, V, T in DATA:
        h = [0]*(N+1)
        for v in V:
            g = [sum(map(int.__mul__, v, r)) for r in f]
            for k in range(N+1):
                h[k] += sum(map(int.__mul__, g[:k+1], g[k::-1]))
        # H = 729 sum_k h_k y^k/(S^2 M^2), y in [-1,1]
        top = LCM*M*M*(CUT*T-S*S)
        a = [top-729*CUT*sum(map(int.__mul__, b, h)) for b in BASIS]
        deep = max(deep, positive(a, lo, hi, skips))
    return deep


def structure():
    rows = tables()
    short = [x for x,y,_ in rows if y==(SHORT,U)]
    check(len(short)==1 and short[0][1]<SHORT, 'short interval certificate')
    single = sorted(short+[x for x,y,_ in rows if y==(0,0)])
    pair = sorted((x, y) for x, y, _ in rows if y not in ((0,0),(SHORT,U)))
    check(len(single) == 193 and len(pair) == 46, 'number of tables')
    A, B = pair[0][0][0], pair[0][1][1]
    check(all(x[0] == A and y[1] == B for x, y in pair), 'the interval R')
    check(all(A <= x[1] < y[0] <= B for x,y in pair), 'positive widths')
    # X_k = [x[1], y[0]], and they cover R = [A,B]
    check(pair[0][0][1] == A and pair[-1][1][0] == B and
          all(p[1][0] == q[0][1] for p, q in zip(pair, pair[1:])), 'cover of R')
    every = sorted(single+[(A, B)])
    check(all(0 <= a < b <= U for a, b in every) and
          all(p[1] < q[0] for p, q in zip(every, every[1:])), 'disjointness')
    check(all(b-a <= 12000000 for a,b in single), 'widths')
    check(all(0 < T < 2*S*S for _, _, T in DATA), 'traces')
    check(CENTERS[0] == R and CENTERS[-1]+R == U and
          all(0 < q-p <= 2*R for p, q in zip(CENTERS, CENTERS[1:])), 'cover of [0,U]')
    e = Q(11, factorial(41))+Q(1, 2*K)
    for _ in range(10):
        e = 30*e+Q(1, 2*K)
    tail = 120000*Q(44, 32)**(N+1)/factorial(N+1)
    # derivatives, then rounding of the 78 x 23 numbers f_k/(k! 32^k)
    other = 120000*20*e*4+120000*3*(N+1)*Q(1, M)
    check(tail+other < Q(8,10**15) < Q(1, CUT), 'error terms')
    print(len(single), 'disjoint intervals, and', len(pair), 'positions in',
          [A/1e9, B/1e9])


if __name__ == '__main__':
    structure()
    with Pool(2) as pool:
        deep = max(pool.imap_unordered(center, CENTERS, chunksize=4))
    print('All', len(DATA), 'tables verified on', len(CENTERS), 'intervals, depth', deep)
    print('At least 193+2 = 195 distinct areas through 37.123451454.')
    print('At least 192+2 = 194 distinct areas through 37.123451455.')

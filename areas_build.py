"""Claude's numerical search for the original support certificates at 37.123451433.

Usage: python3 areas_build.py FOLDER, with FOLDER the code folder of the paper
(design.csv and dual.csv are read there). NumPy, about 5 minutes.
Use extend.py next. The supplied tables are checked directly by areas.py.

Rows of original.csv: 2 intervals to be skipped (4 integers, unit 10^-9), then
the 546 entries of a 78 x 7 matrix, unit 10^-15, row by row.
"""
import csv
import sys
from itertools import combinations_with_replacement
import numpy as np

U = 37.123451433
RAD = .006                       # half-width of the interval around an area
P = list(combinations_with_replacement(range(12), 2))
I, J = np.array(P).T
OM = np.sqrt(121-np.arange(12.)**2)


def read(folder):
    rows = [[int(x) for x in r] for r in list(csv.reader(open(folder+'/design.csv')))[1:]]
    V = np.array([[int(x) for x in r] for r in csv.reader(open(folder+'/dual.csv'))])/1e18
    s, q = np.array(rows, float).T
    return s/1e14, q/1e18, V


def der(t):
    """The column a(s) and its first 2 derivatives."""
    x = np.atleast_1d(t)[:, None]*OM
    w, d, e = (1+np.cos(x))/2, -OM*np.sin(x)/2, -OM**2*np.cos(x)/2
    return (27*w[:, I]*w[:, J], 27*(d[:, I]*w[:, J]+w[:, I]*d[:, J]),
            27*(e[:, I]*w[:, J]+2*d[:, I]*d[:, J]+w[:, I]*e[:, J]))


def newton(s, q, V, free, steps=15):
    """(G-1)V = 0, H = 1 at all nodes, H' = 0 at the free nodes."""
    s, q, V = s.copy(), q.copy(), V.copy()
    r, nv, n, m = 7, 78*7, len(s), len(free)
    for _ in range(steps):
        A, B, C = der(s)
        G = (A*q[:, None]).T@A
        a, b, c = A@V, B@V, C@V
        H1, H2 = 2*(a*b).sum(1), 2*((b*b).sum(1)+(a*c).sum(1))
        R = np.concatenate([(2*(G@V-V)).ravel(), (a*a).sum(1)-1, (q*H1)[free]])
        M = np.zeros((nv+n+m, nv+n+m))
        M[:nv, :nv] = np.kron(2*(G-np.eye(78)), np.eye(r))
        X = np.array([2*np.outer(A[i], a[i]).ravel() for i in range(n)]).T
        Y = np.array([2*q[i]*(np.outer(B[i], a[i])+np.outer(A[i], b[i])).ravel() for i in free]).T
        M[:nv, nv:nv+n], M[nv:nv+n, :nv], M[:nv, nv+n:], M[nv+n:, :nv] = X, X.T, Y, Y.T
        for k, i in enumerate(free):
            M[nv+i, nv+n+k] = M[nv+n+k, nv+i] = H1[i]
            M[nv+n+k, nv+n+k] = q[i]*H2[i]
        sc = 1/np.sqrt(np.maximum(np.linalg.norm(M, axis=1), 1e-12))
        dx = np.linalg.lstsq(M*sc[:, None]*sc, -R*sc, rcond=1e-13)[0]*sc
        if not np.isfinite(dx).all() or abs(dx).max() > 50:
            return None
        V += dx[:nv].reshape(78, r)
        q += dx[nv:nv+n]
        s[free] += dx[nv+n:]
        if abs(dx).max() < 1e-12:
            break
    return (s, q, V) if abs(R).max() < 1e-9 else None


GRID = np.linspace(0, U, 200001)
AG = der(GRID)[0]


def excess(V, skip, extra):
    """tr(V^tV) minus the maximum of H_V outside the interval skip, on extra too."""
    h = ((AG@V)**2).sum(1)
    k = np.where((h[1:-1] >= h[:-2]) & (h[1:-1] >= h[2:]) & (h[1:-1] > .98))[0]+1
    x = GRID[k]
    for _ in range(4):
        A, B, C = der(x)
        a, b, c = A@V, B@V, C@V
        H1, H2 = 2*(a*b).sum(1), 2*((b*b).sum(1)+(a*c).sum(1))
        x = np.clip(x+np.clip(np.where(H2 < 0, -H1/H2, 0), -2e-4, 2e-4), 0, U)
    x = np.concatenate([x, [0, U], skip])
    x = x[((x <= skip[0]) | (x >= skip[1])) & (x >= 0) & (x <= U)]
    x = np.concatenate([x, extra])
    return (V**2).sum()-((der(x)[0]@V)**2).sum(1).max()


def best(V, W, sizes, skip, extra=()):
    return max(((excess(V+e*W, skip, extra), e) for e in sizes), key=lambda p: p[0])


def main(folder):
    s, q, V = read(folder)
    n = len(s)
    s[-1] = U
    s, q, V = newton(s, q, V, list(range(1, n-1)))
    A, B, _ = der(s)
    slope = q[-1]*2*(A[-1]@V)@(B[-1]@V)
    print('Minimal mass on [0,U], minus 1:', q.sum()-1)
    print('S_* is about', U+(q.sum()-1)/slope)
    a, b = A@V, B@V
    M = np.array([(np.outer(A[i], a[i])-V).ravel() for i in range(n)]
                 + [(np.outer(B[i], a[i])+np.outer(A[i], b[i])).ravel() for i in range(1, n-1)])
    sc = np.linalg.norm(M, axis=1)
    Y = -np.ones((n, n))
    Y[range(n), range(n)] = (1-q)/q
    S = np.linalg.lstsq(M/sc[:, None], np.vstack([Y, np.zeros((n-2, n))])/sc[:, None], rcond=1e-9)[0]
    pair = int(np.argmin(np.diff(s)))
    out, worst = [], 9

    def drop(j):
        keep = [i for i in range(n) if i != j]
        return newton(s[keep], q[keep], V, [i for i in range(n-1) if keep[i] not in (0, n-1)])

    def row(skips, V1):
        z = [round(x*1e9) for x in skips]
        out.append(z+[round(x*1e15) for x in V1.ravel()])

    for j in range(n):
        if j in (pair, pair+1):
            continue
        skip = (s[j]-RAD, s[j]+RAD)
        W = S[:, j].reshape(78, 7)
        C = ((AG@W)**2).sum(1)-(W**2).sum()
        top = max(1, C[(GRID < skip[0]) | (GRID > skip[1])].max())
        m, e = best(V, W, 2.**np.arange(-4, 3, .5)/top, skip)
        if m < 1.5e-9:           # the smallest probability needs the exact solution
            z = drop(j)
            if z is None:
                raise ArithmeticError(f'no convergence at {s[j]}, margin {m}')
            u, _, w = np.linalg.svd(z[2].T@V)
            W = z[2]@(u@w)-V
            print('Smallest probability', q[j], 'at', s[j], ': mass without it, minus 1:', z[1].sum()-1)
            m, e = best(V, W, [.3, .5, .7, .9, .98, 1], skip)
        worst = min(worst, m)
        row((max(skip[0], 0), min(skip[1], U), 0, 0), V+e*W)

    # The close pair. One area in R is not enough, wherever it is.
    R0, R1, K = round(s[pair]-.02, 9), round(s[pair+1]+.02, 9), 46
    ed = np.round(np.linspace(R0, R1, K+1), 9)
    keep = [i for i in range(n) if i != pair+1]
    s2, q2 = s[keep].copy(), q[keep].copy()
    q2[pair] += q[pair+1]
    s2[pair] = (q[pair]*s[pair]+q[pair+1]*s[pair+1])/q2[pair]
    merged = newton(s2, q2, V, list(range(1, n-2)))
    print('Pair', s[pair], s[pair+1], ': mass with a single area there, minus 1:', merged[1].sum()-1)
    mid, sols, tabs = (ed[1:]+ed[:-1])/2, {}, {}
    for k in np.argsort(abs(mid-merged[0][pair])):
        old = merged if not sols else sols[min(sols, key=lambda i: abs(i-k))]
        s3 = old[0].copy()
        s3[pair] = mid[k]
        z = newton(s3, old[1], old[2], [i for i in range(1, n-2) if i != pair])
        if z:
            sols[k] = z
        else:
            z = sols[min(sols, key=lambda i: abs(i-k))]
        u, _, w = np.linalg.svd(z[2].T@V)
        W = z[2]@(u@w)-V
        m, e = best(V, W, [1e-4, 3e-4, .001, .003, .01, .02, .03, .05, .1, .2, .3, .5, .7, 1],
                    (R0, R1), np.linspace(ed[k], ed[k+1], 41))
        worst = min(worst, m)
        tabs[k] = ((R0, ed[k], ed[k+1], R1), V+e*W)
    for k in sorted(tabs):
        row(*tabs[k])
    print(len(out), 'tables, smallest margin', worst)
    with open('original.csv', 'w') as f:
        csv.writer(f, lineterminator='\n').writerows(out)


if __name__ == '__main__':
    main(sys.argv[1])

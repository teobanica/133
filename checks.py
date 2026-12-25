"""Reproduce the exact rank and graph checks for Identifying pair loss in a cold holmium gas.

Python 3.10+ standard library. Run with assertions enabled.
--conditioning also computes singular values with NumPy.
No experimental trace is simulated or fitted.
"""
from collections import Counter, defaultdict
from fractions import Fraction as Q
from itertools import combinations_with_replacement
from math import pi, sqrt, exp
import sys


def pairs(F):
    return list(combinations_with_replacement(range(F+1), 2))


def rank(rows):
    """Row reduction over the rationals using the first nonzero pivot."""
    basis = {}
    for row in rows:
        a = {i: Q(v) for i, v in enumerate(row) if v}
        while a:
            k = min(a)
            if k not in basis:
                basis[k] = {i: v/a[k] for i, v in a.items()}
                break
            c = a[k]
            for i, v in basis[k].items():
                a[i] = a.get(i, 0) - c*v
                if not a[i]:
                    del a[i]
    return len(basis)


def attenuation(F):
    E = pairs(F)
    shells = defaultdict(list)
    for i, j in E:
        shells[i*i+j*j].append((i, j))
    rows = [[int(i*i+j*j == k) for i, j in E] for k in sorted(shells)]
    rows += [[int(i == k)+int(j == k) for i, j in E] for k in range(F+1)]
    return E, shells, rows


def invariants(i):
    return (1, i*i, i%2, int(i%3 == 0), int(i%4 == 2),
            (0, 1, -1, -1, 1)[i%5])


def check_relations():
    # The 4 periodic invariants factor through the sum modulo 4,3,16,5.
    # For the mod-3 indicator, mod 3 already suffices.
    for index, period in ((2,4), (3,3), (4,16), (5,5)):
        seen = {}
        for i,j in pairs(period-1):
            v = invariants(i)[index]+invariants(j)[index]
            assert seen.setdefault((i*i+j*j) % period, v) == v
    assert rank([invariants(i) for i in [0,1,2,3,4,6]]) == 6
    for n in range(7,1001):
        a = next(a for a in range(-2,3) if (3*n+4*a)%5 == 0)
        x, y = (3*n+4*a)//5, (4*n-3*a)//5
        assert n*n+a*a == x*x+y*y and max(abs(x),abs(y),abs(a)) < n
    for F in range(17):
        E, shells, rows = attenuation(F)
        r = rank(rows)
        expected = len(E) if F <= 5 else len(shells)+F-5
        assert r == expected
        if F <= 10:
            assert r == len(E)
        if F in [4, 6, 8, 9, 10, 11, 12, 13, 16]:
            print('F, pairs, shells, joint rank:',F,len(E),len(shells),r)
    E,shells,rows = attenuation(11)
    plus = [(0,10),(1,8),(2,11),(3,4),(5,5),(6,7),(7,9)]
    minus = [(0,5),(1,7),(2,9),(3,11),(4,7),(5,10),(6,8)]
    vec = [int(e in plus)-int(e in minus) for e in E]
    assert len(E)==78 and len(shells)==71 and rank(rows)==77
    assert all(sum(a*b for a,b in zip(w,vec)) == 0 for w in rows)
    # A single setting with changed retention of the |m|=5 class.
    x = [Q(1) if i!=5 else Q(1,2) for i in range(12)]
    bonus = [x[i]*x[j] for i,j in E]
    assert sum(a*b for a,b in zip(bonus,vec)) == Q(1,4)
    assert rank(rows+[bonus])==78
    print('Double representations:',{k:v for k,v in sorted(shells.items()) if len(v)>1})


def cos_column(i,j):
    # Fourier coefficients of twice cos(i^2 theta) cos(j^2 theta).
    return Counter([j*j-i*i,j*j+i*i])


def cosine(F):
    # Each row is 8 times the cosine coefficients of one product w_i w_j.
    rows = []
    for i,j in pairs(F):
        v = cos_column(i,j)
        v.update([0,0,i*i,i*i,j*j,j*j])
        rows.append([v[k] for k in range(2*F*F+1)])
    return rows


def check_cosines():
    active = {ij:cos_column(*ij) for ij in pairs(16)}
    rounds=[]
    while True:
        degree = Counter(k for c in active.values() for k in c.elements())
        leaves = [ij for ij,c in active.items() if any(degree[k]==1 for k in c)]
        if not leaves:
            break
        rounds.append(len(leaves))
        for ij in leaves:
            del active[ij]
    assert rounds == [105,21,8,2]
    assert set(active) == {(0,j) for j in range(17)}
    assert len(set(k for c in active.values() for k in c))==17
    print('F=16, deleted by round:',rounds,'remaining loops:',len(active))
    def totals(terms):
        return sum((cos_column(i,j) for i,j in terms),Counter())
    assert totals([(5,5),(11,13),(12,12)])==totals([(0,0),(1,7),(1,17)])
    for F in (11,16,17):
        r=rank(cosine(F))
        assert r=={11:78,16:153,17:170}[F]
        print('F, cosine rank:',F,r)
    if '--conditioning' in sys.argv:
        import numpy as np
        M = np.array(cosine(11),float).T/8
        M[1:] /= sqrt(2)
        sv = np.linalg.svd(M,compute_uv=False)
        print('Cosine scan: least and largest singular values, inverse norm:',
              sv[-1],sv[0],1/sv[-1])
        theta = (np.arange(243)+.5)*pi/243
        W = (1+np.cos(theta[:,None]*np.arange(12)[None,:]**2))/2
        C = np.array([W[:,i]*W[:,j] for i,j in pairs(11)]).T
        assert np.allclose(np.linalg.svd(C/sqrt(243),compute_uv=False),sv)


def scales():
    print('Illustrative T3/T2 at fixed K2 and calibration:',1.5*(55.7/27.2)**(2/3))
    # Synthetic normalized quadratic decay and geometric mixture.
    a,b,t = 7.,20.,.038
    q=b/(a+b)
    y=exp(-a*t)/(1+(b/a)*(1-exp(-a*t)))
    assert abs(y-sum((1-q)*q**(j-1)*exp(-a*j*t) for j in range(1,201)))<1e-14
    print('First unmatched Gaussian quadrature bound for 12 rates:',4/16**12)


from math import factorial, prod, cos
from itertools import product, permutations


def determinant(mat):
    n = len(mat)
    return sum((-1)**sum(p[i] > p[j] for i in range(n) for j in range(i+1, n))
               * prod(mat[i][p[i]] for i in range(n)) for p in permutations(range(n)))


def check_elimination(F):
    # The integer construction in Section 5 with no matrix inverses.
    E, shells, rows = attenuation(F)
    selected = {min(group, key=lambda e: e[1]) for group in shells.values()}
    diff = {}
    for group in shells.values():
        anchor = min(group, key=lambda e: e[1])
        for e in group:
            if e != anchor:
                diff[e] = [int(f == e)-int(f == anchor) for f in E]
    pivots = {5: (0, 5)}
    for n in range(7, F+1):
        a = next(a for a in range(-2, 3) if (3*n+4*a) % 5 == 0)
        pivots[n] = (abs(a), n)
    free = sorted(set(E)-selected-set(pivots.values()))
    assert len(free) == len(E)-len(shells)-F+5
    def inner(x, y):
        return sum(a*b for a, b in zip(x,y))
    for e in free:
        x = diff[e]
        for n in sorted(pivots, reverse=True):
            c = inner(x, rows[len(shells)+n])
            x = [a-c*b for a, b in zip(x, diff[pivots[n]])]
        assert all(inner(x, r) == 0 for r in rows)
        assert all(x[E.index(f)] == int(e == f) for f in free)


def extra_checks():
    mat = [invariants(i) for i in (0,1,2,3,4,6)]
    assert abs(determinant(mat)) == 120
    for F in range(6, 21):
        check_elimination(F)
    print('Korec determinant absolute value 120; integer elimination passed for F=6,...,20.')
    from pulse import H, PAIRS
    E, groups, rows = attenuation(11)
    assert PAIRS == E
    assert sorted(k for k in groups if len(groups[k]) > 1) == [25,50,65,85,100,125,130]
    assert all(sum(a*b for a,b in zip(w,H)) == 0 for w in rows)
    # Q_H is affine in all variables other than x5. The remaining
    # parabola reaches its minimum at (x0+x10)/2, also covered below.
    lo, hi = 0, 0
    for vals in product((0,1), repeat=11):
        for half in [0,1,2]:
            x = [2*v for v in vals]
            x.insert(5, half)
            h = sum(a*x[i]*x[j] for a,(i,j) in zip(H,E))
            assert h == ((x[0]-x[5])*(x[10]-x[5])+(x[1]-x[6])*(x[8]-x[7])
                         +(x[4]-x[11])*(x[3]-x[7])+(x[2]-x[7])*(x[11]-x[9]))
            lo,hi = min(lo,h), max(hi,h)
    assert (lo, hi) == (-9,12)
    print('Q_H range:', Q(lo,4), Q(hi,4))
    # A divided difference gives a nearly invisible, non-null direction.
    c = [Q(factorial(12),2*prod(i*i-j*j for j in range(7) if j!=i)) for i in range(7)]
    assert c == [462,-792,495,-220,66,-12,1]
    assert all(sum(t*i**(2*k) for i,t in enumerate(c)) == 0 for k in range(6))
    # Use a rational lower bound on exp(1) from its positive Taylor series.
    lower = sum(Q(1,factorial(j)) for j in range(9))
    upper = (Q(factorial(12),2*factorial(6)*792)*(6/(85*lower))**6)**2
    assert upper < Q(2, 10**14)
    print('Sweep example, rigorous upper bound below',1.66e-14)
    assert upper < Q(166,10**16)
    assert abs(1.5*(55.7/27.2)**(2/3)-2.42) < .005


def plot_coordinates():
    """Embedded TikZ data for the resonant response in Section 7."""
    from pulse import PAIRS, H
    def profile(s):
        v = [(1+cos(s*sqrt(121-i*i)))/2 for i in range(12)]
        return sum(h*v[i]*v[j] for h,(i,j) in zip(H, PAIRS))
    pts = [f'({n/40:g},{profile(n/40):.5f})' for n in range(481)]
    return '\n'.join(' '.join(pts[i:i+5]) for i in range(0,len(pts),5))



if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Assertions must be enabled.')
    if "--plot" in sys.argv:
        print(plot_coordinates())
        sys.exit()
    scales()
    check_relations()
    extra_checks()
    check_cosines()

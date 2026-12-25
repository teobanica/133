"""Numerical illustrations for Sections 3, 4, 7, 8 and 9. Requires NumPy.

The integer certificates are independent of this file.
"""
import csv
from math import cosh, exp, log, pi, sqrt
from itertools import combinations_with_replacement
from pathlib import Path
import numpy as np


def root(f):
    a, b = .1, 4.
    assert f(a) > 0 and f(b) < 0
    for _ in range(60):
        x = (a+b)/2
        if f(x) > 0:
            a = x
        else:
            b = x
    return (a+b)/2


def survival(u, t):
    # Illustration only, with unthinned starting signal set to one.
    a, b = 8.42, 55.7
    return exp(-a*t)/(1+u*b/a*(1-exp(-a*t)))


def solution():
    with (Path(__file__).parent/'design.csv').open() as f:
        rows = list(csv.reader(f))[1:]
    return np.array([int(a)/1e14 for a, _ in rows]), np.array([int(q)/1e18 for _, q in rows])


def norms(s, p, shift=0.):
    # The column indexed by i=11 is identically 1.
    i = np.arange(11)
    D = 121-i*i
    R = D+(i*shift)**2
    w = np.ones((len(s), 12))
    w[:, :11] -= (D/R)*np.sin(.5*s[:,None]*np.sqrt(R))**2
    I,J = np.array(list(combinations_with_replacement(range(12), 2))).T
    X = np.sqrt(p)[:,None]*w[:,I]*w[:,J]
    values = np.linalg.svd(X,compute_uv=False)
    return 1/values[-1], sum(values**-2)


def main():
    for v in (.5,.25):
        print('Root for v =', v, root(lambda x: (1-v)*x-log(cosh(x))))
    print('Guard threshold',root(lambda x: 3*(1-exp(-x))-x))
    print('20 ms',[(u, survival(u,.02)) for u in (1, .5, .25)])
    # Differential Zeeman shift per unit m in MHz/G.
    g, r, beta = 1.1951429, .0006423, 13.996244917
    delta = (g+r)*24*(1/110-1/132)*beta/10
    s, p = solution()
    print('Shift (kHz/G)', delta*1000)
    print('Longest pulse (microseconds)', s[-1]/(2*pi), 'phase factor', 11*s[-1])
    print('Settings   resonant norm   trace of inverse    detuned norm')
    traces = {}
    for n in (195, 340, 384):
        if n!=195:
            s, p = np.linspace(0,383/8,n), np.full(n,1/n)
        inv, traces[n] = norms(s,p)
        detuned,_ = norms(s,p,.006086)
        print(f'{n:8}   {inv:13.6f}    {traces[n]:15.5f}    {detuned:12.6f}')
    print('RMS ratio',sqrt(traces[195]/traces[384]))


if __name__ == '__main__':
    main()

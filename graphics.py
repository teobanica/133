"""Reproduce the TikZ coordinates in Sections 3 and 8.

Run python3 graphics.py to print the blocks in manuscript order.
Floating point evaluations are used for plotting only. The verification
of both bounds in Section 8 is independent of these illustrations.
"""
from csv import reader
from itertools import combinations_with_replacement
from math import cos, exp, sqrt
from pathlib import Path

HERE = Path(__file__).resolve().parent
PAIRS = list(combinations_with_replacement(range(12), 2))


def line(points):
    values = ['({:.7f},{:.7f})'.format(x,y) for x,y in points]
    return '\n'.join(' '.join(values[i:i+4]) for i in range(0,len(values),4))


def examples():
    # The vertical coordinate is the difference of fractions lost, in percent.
    def difference(t):
        z = exp(-t)
        return 100*(-1+10*z-4*z**5-5*z**6)/56
    return line((j/50,difference(j/50)) for j in range(201))


def design():
    with open(HERE/'design.csv') as f:
        rows = list(reader(f))[1:]
    return '\n'.join('({:.6f},0)--({:.6f},{:.6f})'.format(
        int(i)/1e14,int(i)/1e14,int(q)/1e16) for i,q in rows)


def profile():
    with open(HERE/'dual.csv') as f:
        B = [[int(v)/1e18 for v in r] for r in reader(f)]
    T = sum(x*x for row in B for x in row)
    def ratio(s):
        w = [(1+cos(s*sqrt(121-i*i)))/2 for i in range(12)]
        a = [27*w[i]*w[j] for i,j in PAIRS]
        return sum(sum(x*y for x,y in zip(a,col))**2 for col in zip(*B)) / T
    # Plot coordinates are s-36 to keep TikZ dimensions small.
    L = 37.123451432
    return [line((s-36,ratio(s)) for s in pts) for pts in (
        [36+i/400 for i in range(450)] + [L],
        [L] + [36+i/400 for i in range(450,481)])]


if __name__ == '__main__':
    print(examples(),design(),*profile(),sep='\n\n')

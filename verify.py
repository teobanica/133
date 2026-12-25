"""Integer proof for the resonant pulse bound in Theorems 8.3 to 8.5.

Requires Python >=3.10, standard library only. Run python3 verify.py.
Reads design.csv, fewer.csv and dual.csv from this directory. No optimizer is used.
"""
from csv import reader
from math import comb, factorial
from pathlib import Path
from itertools import combinations_with_replacement
from fractions import Fraction as Q

ROOT = Path(__file__).resolve().parent
L, U = 37123451432, 37123451433  # divided by 10^9
K = 1 << 150
T = 10**18
N = 22
PAIRS = list(combinations_with_replacement(range(12), 2))
D = [121-i*i for i in range(12)]


def check(ok, label):
    if not ok:
        raise ArithmeticError(label)


def rows(name, header=False):
    with open(ROOT/name) as f:
        it = reader(f)
        if header:
            next(it)
        return [[int(v) for v in row] for row in it]


def rnd(a, b):
    return (2*a+b)//(2*b)


# cos(sqrt(d) t) and its time derivative, both scaled by K.
# Exact evaluation at t/1024, then 10 rounded doublings.
def trig(d, num, den):
    den *= 1024
    z = num*num*d
    den2 = den*den
    check(0 <= z < den2, "reduced angle")
    # cos:  sum (-z/den2)^i/(2i)! through i=20
    # sinc: sum (-z/den2)^i/(2i+1)! through i=19
    pc = ps = 1
    m = 1
    for j in range(1,21):
        m *= den2
        pc = m*(factorial(40)//factorial(40-2*j))-z*pc
        if j < 20:
            ps = m*(factorial(39)//factorial(39-2*j))-z*ps
    c = rnd(K*pc, m*factorial(40))
    v = rnd(-K*d*num*ps, den*(m//den2)*factorial(39))
    for _ in range(10):
        c, v = rnd(2*c*c-K*K,K), rnd(2*c*v,K)
    return c,v


def positive(A):
    # Fraction-free elimination on the upper triangle.
    prev = 1
    for j, row in enumerate(A):
        pivot = row[j]
        check(pivot > 0, f"leading minor {j+1}")
        for i in range(j+1,len(A)):
            r = A[i]
            w = row[i]
            for k in range(i,len(A)):
                r[k], rem = divmod(pivot*r[k]-w*row[k],prev)
                check(rem == 0, "exact division")
        prev = pivot
    print(len(A), "positive leading minors, determinant bits", prev.bit_length())


def upper(name, n, endpoint):
    data = rows(name, True)
    check(len(data)==n and sum(q for _,q in data)==T, "probability")
    check(all(0 <= t <= endpoint*10**5 and q>0 for t,q in data), "bounded support")
    check(len(set(t for t,q in data))==n and max(t for t,q in data)==endpoint*10**5, "nodes")
    M = 1 << 60
    cols = [[] for _ in PAIRS]
    for t,_ in data:
        w = [K+trig(d,t,10**14)[0] for d in D]
        for col,(i,j) in zip(cols,PAIRS):
            col.append(rnd(27*M*w[i]*w[j],4*K*K))
    A = [[0]*78 for _ in PAIRS]
    for i,c in enumerate(cols):
        u = [x*q for x,(_,q) in zip(c,data)]
        for j in range(i,78):
            A[i][j] = 10**11*sum(x*y for x,y in zip(u,cols[j]))
        A[i][i] -= (10**11+1)*M*M*T
    positive(A)
    check((Q(1,2*M)+Q(54,10**23)) < Q(1,10**18), "entry error")
    check(Q(78*55,10**18)<Q(1,10**11), "Gram perturbation")
    print("Upper bound certified using",n,"nodes.")


# Derivatives of a product at one center, without factorial denominators.
BIN = [[comb(k,i) for i in range(k+1)] for k in range(N+1)]


def mult(a,b):
    return [sum(c*a[i]*b[k-i] for i,c in enumerate(row)) for k,row in enumerate(BIN)]


def wt(d,t):
    c,v = trig(d,t,10**9)
    a = [c,v]
    for _ in range(2,N+1):
        a.append(-d*a[-2])
    a[0] += K
    return a  # 2K times the derivatives of the retention


def derivatives(t,Z):
    w = [wt(d,t) for d in D]
    f = [mult(w[i],w[j]) for i,j in PAIRS]
    projected = [[sum(z*x for z,x in zip(col,r)) for r in zip(*f)] for col in Z]
    return [729*sum(r) for r in zip(*(mult(v,v) for v in projected))]
    # h = ||B^t 27f||^2; scale is 16*K^4*T^2.


# Map the derivatives at t to Bernstein coefficients on [t-1/32,t+1/32].
# The extra common scale is (N!)^2 32^N.
def factor(i,k):
    total = sum((-1)**(k-p)*comb(k,p)*comb(N-k,i-p)
                for p in range(max(0,i-(N-k)),min(i,k)+1))
    return total*factorial(i)*factorial(N-i)*(factorial(N)//factorial(k))*32**(N-k)


BASIS = [[factor(i,k) for k in range(N+1)] for i in range(N+1)]


def certify(a,depth=0):
    # Bernstein coefficients of the upper threshold minus the polynomial.
    if min(a)>0:
        return 1,depth
    check(depth < 36 and a[0]>0 and a[-1]>0, "Bernstein subdivision")
    left,right = [],[]
    for k in range(N+1):
        left.append(a[0] << (N-k))
        right.append(a[-1] << (N-k))
        a = [p+q for p,q in zip(a,a[1:])]
    nl,dl = certify(left,depth+1)
    nr,dr = certify(right[::-1],depth+1)
    return nl+nr,max(dl,dr)


def lower():
    A = rows("dual.csv")
    check(len(A)==78 and all(len(r)==7 for r in A), "dual dimensions")
    Z = list(zip(*A))
    trace = sum(z*z for col in Z for z in col)
    check(T*T < trace < 2*T*T, "dual norm")
    margin = 10**10
    check(120000*Q(44,32)**(N+1)/factorial(N+1)<Q(8,10**15), "Taylor tail")
    check(Q(10*120000*5,10**23)<Q(1,10**15), "derivative errors")
    check(Q(9,10**15)<1/Q(margin), "margin")
    base = (margin*trace-T*T)*16*K**4*factorial(N)**2*32**N
    rad = 10**9//32
    centers = list(range(rad,L-rad,2*rad))+[L-rad]
    check(centers[0]-rad==0 and centers[-1]+rad==L and
          all(0<b-a<=2*rad for a,b in zip(centers,centers[1:])), "cover")
    count = deepest = 0
    for t in centers:
        d=derivatives(t,Z)
        b=[base-margin*sum(x*y for x,y in zip(row,d)) for row in BASIS]
        n,depth=certify(b)
        count+=n
        deepest=max(deepest,depth)
    print("Lower bound certified on the entire interval.")
    print("Initial intervals",len(centers),"final intervals",count,"max depth",deepest)



def equal():
    from itertools import combinations
    # All 78 nodes have weight 1/78. Free coordinates scaled by 6.
    rows = [[0]*11]
    for i in range(11):
        rows.append([0 if j == i else 6 for j in range(11)])
        rows.append([6 if j == i else 3 for j in range(11)])
    for i, j in combinations(range(11), 2):
        rows.append([0 if k in (i,j) else 4 for k in range(11)])
    check(len(rows)==len(set(map(tuple,rows)))==78,"distinct nodes")
    C = list(combinations_with_replacement(range(12), 2))
    F = [[x[i]*x[j] for i,j in C] for y in rows for x in [y+[6]]]
    A = [[24**2*sum(v[i]*v[j] for v in F)-78*6**4*(i==j)
          for j in range(78)] for i in range(78)]
    positive(A)


if __name__=="__main__":
    check(Q(11,factorial(41))+Q(1,2*K)<Q(1,10**39), "initial trig error")
    # The doubling map is 30-Lipschitz in the box |c|<=2, |v|<=12.
    e=Q(1,10**39)
    for _ in range(10):
        e=30*e+Q(1,2*K)
    check(e<Q(1,10**23), "trig error")
    upper("design.csv", 195, U)
    upper("fewer.csv", 194, 37123451455)
    equal()
    print("78 equally weighted cube points, inverse norm below 24.")
    lower()
    print("37.123451432 < S_min < 37.123451433")

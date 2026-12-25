"""Exact coefficient and example checks for the finite-time theorem.
The argument for arbitrary clouds and thinning fractions is in Section 3 of the paper.
"""
from fractions import Fraction as Q
from functools import lru_cache


def check(ok, label):
    if not ok:
        raise ArithmeticError(label)


def multiplier(weights, k):
    return sum(a*u**k for a, u in zip(weights,(Q(1), Q(1,2), Q(1,4))))


def series():
    # For powers u^k in d_t(u), check signs separately from alternating (-1)^(k+1).
    C, R = (1,-3,2), (-2,10,-8)
    check(multiplier(C,1)==0 and multiplier(C,2)==Q(3,8), "residual")
    check(multiplier(R,1)==1 and multiplier(R,2)==0, "linear and quadratic terms")
    check(multiplier(R,3)==-Q(7,8), "first correction")
    for k in range(2,101):
        c = (1-Q(1,2**k))*(1-Q(1,2**(k-1)))
        check(multiplier(C,k)==c and multiplier(R,k+1)==-2*(1-Q(1,2**(k+1)))*(1-Q(1,2**(k-1))), "factorization")
        check(multiplier(R,k+2)/multiplier(R,k+1)<=Q(45,28), "R ratio")
        # Ratio (1 - 2^(-k-1))/(1 - 2^(1-k)) decreases from 7/4.
        check(multiplier(C,k+1)/c<=Q(7,4), "ratio")
    print("Three-fraction coefficients checked.")


# Guard 0 removes 1 at rate 5. Atom 1 removes targets 2,...,6 at rate 1.
# Enumerate all initial subsets and the full removal process via first events.
@lru_cache(None)
def eventual_losses(mask):
    rates = []
    if mask & 3 == 3:
        rates.append((5,mask ^ 2))
    if mask & 2:
        for i in range(2,7):
            if mask & (1<<i):
                rates.append((1,mask ^ (1<<i)))
    if not rates:
        return Q(0)
    return 1+sum(r*eventual_losses(n) for r,n in rates)/sum(r for r,_ in rates)


def limit(u):
    return sum(u**m.bit_count()*(1-u)**(7-m.bit_count())*eventual_losses(m)
               for m in range(128))/(7*u)


if __name__ == "__main__":
    series()
    for u in (Q(1),Q(1,2),Q(1,4)):
        z=limit(u)
        check(z==(u+5*u*(1-u+u/6))/7, "guard example")
        print("Retention",u,"late normalized loss",z)
    check(limit(Q(1))==Q(11,42)<Q(47,168)==limit(Q(1,2)), "reversed ordering")


    # Exact coefficients of 56 t(d_t(1) - d_t(1/2)), in powers of z = exp(-t).
    def coeff(u):
        # For a retained target j, a competing rate-5 removal of atom 1
        # changes 1-z to (1-z^6)/6 when atoms 0 and 1 are retained.
        a, b, c = 8*u, 40*u*(1-u), 40*u*u/6
        return (a+b+c, -b, -a, -c)  # z^0, z^1, z^5, z^6
    p = tuple(a-b for a,b in zip(coeff(Q(1)),coeff(Q(1,2))))
    check(p == (-1,10,-4,-5), "difference polynomial")
    def poly(z):
        return p[0]+p[1]*z+p[2]*z**5+p[3]*z**6
    check(poly(Q(1,10))<0<poly(Q(100005,10**6)) and poly(Q(1))==0,
          "root bracket")
    print("Nontrivial root of the difference polynomial lies in (0.1, 0.100005).")

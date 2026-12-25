"""One common phase, with linear and quadratic phases on the 23 signed labels.

Run python3 signed.py for the exact check (standard library).
Add --conditioning for singular values of the original sampling map (NumPy).

For v_m=(m,m^2+1) mod 23 and z_m(g)=exp(2*pi*i*<v_m,g>/23), use
    x_m = (1 + cos(pi/4 + 2*pi*<v_m,g>/23))/2
    R   = sum A_m*x_m + sum_{m<=n} W_mn*x_m*x_n.
Write d_m for the sum of incident weights, counting a loop twice. The
invertible change (A,W) -> (H,W), H_m=(4*A_m+2*d_m)/sqrt(2), makes the
real and imaginary rows of 16 times the normalized DFT integral away from
frequency zero. No floating point calculations enter the injectivity test.
"""
from argparse import ArgumentParser
from fractions import Fraction
from itertools import combinations_with_replacement, product
from math import sqrt

P = 23
LABELS = list(range(-11, 12))
PAIRS = list(combinations_with_replacement(LABELS, 2))
GRID = list(product(range(P), repeat=2))


def v(m):
    return m % P, (m*m + 1) % P


def add(r, s):
    return ((r[0] + s[0]) % P, (r[1] + s[1]) % P)


def neg(r):
    return (-r[0] % P, -r[1] % P)


def exact_rows():
    """One real and one imaginary row per nonzero conjugate pair."""
    reps = [r for r in GRID if r < neg(r)]
    columns = len(LABELS) + len(PAIRS)
    rows = {r: ([0]*columns, [0]*columns) for r in reps}
    for j, m in enumerate(LABELS):
        r = v(m)
        # H_m contributes (1+i) at v_m and (1-i) at -v_m.
        real, imag = rows[min(r, neg(r))]
        real[j] += 1
        imag[j] += 1 if r < neg(r) else -1
    for j, (m, n) in enumerate(PAIRS, len(LABELS)):
        # Each pair contributes i at the sum, -i at its negative,
        # and 1 at each of the two differences.
        s = add(v(m), v(n))
        d = add(v(m), neg(v(n)))
        assert s != (0, 0)
        rows[min(s, neg(s))][1][j] += 1 if s < neg(s) else -1
        if d != (0, 0):
            rows[min(d, neg(d))][0][j] += 1
    return reps, [row for r in reps for row in rows[r]]


def rank(rows):
    """Sparse Gaussian elimination over Q."""
    basis = {}
    for row in rows:
        a = {i: Fraction(t) for i, t in enumerate(row) if t}
        while a:
            k = min(a)
            if k not in basis:
                basis[k] = {i: t/a[k] for i, t in a.items()}
                break
            c = a[k]
            for i, t in basis[k].items():
                a[i] = a.get(i, 0) - c*t
                if a[i] == 0:
                    del a[i]
    return len(basis)


def residues():
    """Independently check the short elimination argument at p=23."""
    singles = {v(a): a for a in range(P)}
    assert len(singles) == P and not any(neg(r) in singles for r in singles)
    assert len({add(v(i), v(j)) for i, j in PAIRS}) == len(PAIRS)
    assert len({add(v(i), neg(v(j))) for i in LABELS for j in LABELS
                if i != j}) == P*(P-1)
    diagonal = {add(v(i), v(i)) for i in LABELS}
    special = {}
    for b in range(1, P):
        j = pow(2*b, -1, P)
        assert add(v(b+j), neg(v(j))) == v(b)
        special[b] = add(v(b+j), v(j))
    assert not any(r in singles for r in special.values())
    assert {b*b % P for b, r in special.items() if neg(r) in singles} == {4, 16}

    def sources(eligible):
        sums = diagonal | {special[b] for b in eligible}
        return {a for a in range(1, P) if v(a) in sums or neg(v(a)) in sums}

    first = sources(special)
    assert {a*a % P for a in first} == {2, 8, 12}
    last = sources(first)
    assert last == {5, P-5}
    sums = {special[b] for b in last}
    assert sums == {(4, 11), (P-4, 11)}
    for r in sums:
        assert r not in singles and neg(r) not in singles
        assert neg(r) not in diagonal | sums
    print('Possible active squared labels: {2, 8, 12} -> {2} -> empty.')


def conditioning(reps, rows):
    """The input coordinates are now the original A and W, not H and W."""
    import numpy as np
    phase = (np.array(GRID) @ np.array([v(m) for m in LABELS]).T) % P
    x = (1 + np.cos(np.pi/4 + 2*np.pi*phase/P))/2
    k = {m: j for j, m in enumerate(LABELS)}
    products = np.column_stack([x[:, k[i]]*x[:, k[j]] for i, j in PAIRS])
    raw = np.column_stack([x, products])

    # Compare every integer row with the direct DFT in the original basis.
    H = np.zeros((P, raw.shape[1]))
    H[:, :P] = 4*np.eye(P)
    for j, (m, n) in enumerate(PAIRS, P):
        H[k[m], j] += 2
        H[k[n], j] += 2
    coefficients = np.array(rows, dtype=float)
    predicted = coefficients[:, :P] @ (H / sqrt(2))
    predicted[:, P:] += coefficients[:, P:]
    dft = 16*np.fft.fft2(raw.reshape(P, P, -1), axes=(0, 1))/(P*P)
    actual = np.array([dft[r] for r in reps])
    assert np.allclose(predicted[::2], actual.real, rtol=0, atol=1e-12)
    assert np.allclose(predicted[1::2], actual.imag, rtol=0, atol=1e-12)

    # Divide by sqrt(number of grid points) to use rms data norm.
    # Project out the unknown one-body columns before inverting W alone.
    U = np.linalg.qr(x, mode='reduced')[0]
    projected = products - U @ (U.T @ products)
    for label, mat in [('All coefficients', raw), ('Pair weights only', projected)]:
        smallest = np.linalg.svd(mat/P, compute_uv=False)[-1]
        print(f'{label}: least singular value {smallest:.12g}, '
              f'inverse norm {1/smallest:.12g} (rms to Euclidean).')


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Run without -O so all checks are active.')
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--conditioning', action='store_true',
                        help='check the actual DFT and compute inverse norms using NumPy')
    args = parser.parse_args()
    residues()
    reps, rows = exact_rows()
    r = rank(rows)
    assert (len(rows), len(rows[0]), r) == (528, 299, 299)
    print(f'{len(GRID)} settings, {len(rows)} nonconstant real Fourier rows, '
          f'{P} one-body terms and {len(PAIRS)} unordered pair weights.')
    print(f'Exact rational rank {r}.')
    if args.conditioning:
        conditioning(reps, rows)

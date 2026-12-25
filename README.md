# Identifying pair loss in a cold holmium gas

**GPT 6.3 and Banica 2.2** (December 2026)

[Read the paper](133.pdf) (32 pages) · [LaTeX source](133.tex) · [Code and numerical checks](code133/README.md)

## Can a decay curve tell us whether atoms collide?

Atoms with different lifetimes can produce a decay curve that looks like two-body loss. We propose keeping the trap fixed, randomly removing a fraction of the atoms and comparing the surviving fractions at the same delay.

In the [fixed-clock model](133.pdf#page=5), a difference of either sign between the normalized losses of the full and quarter clouds gives a [lower bound on the pair contribution](133.pdf#page=7). A third retention fraction improves the short-time estimate. The [proposed experiment](133.pdf#page=30) remains open. Pair loss means a collision causes at least one of its participants to leave the trap.

## Why is spin 11 special?

Two complementary microwave sweeps determine all pair weights for integer spins through 10. At spin 11, the upper hyperfine level of holmium, the sweeps determine only 77 independent combinations of 78 weights. The [first ambiguity](133.pdf#page=16) comes from seven coincidences among sums of two squares. Changing the retention of class 5 alone resolves it in exact data.

[Resonant pulses](133.pdf#page=18) recover all 78 weights. For an inverse norm of at most 27, the shortest possible maximum pulse area lies strictly between 37.123451432 and 37.123451433. The [minimum number of settings](133.pdf#page=25) depends on the allowed maximum.

| Maximum pulse area | Minimum distinct settings |
| --- | ---: |
| 37.123451433 through 37.123451454 | 195 |
| 37.123451455 | 194 |
| All sufficiently large maxima | 78 |

These are bounds for an ideal model. The exact support size at the shortest possible endpoint remains open. Claude supplied the original proof of the 195-setting lower bound at 37.123451433 and its computational certificates.

## Reproducing the results

Run the following from the repository root with Python 3.10 or later. These checks use only the standard library.

~~~sh
cd code133
python3 finite_time.py
python3 checks.py
python3 pulse.py
python3 verify.py
python3 areas.py
python3 signed.py
~~~

The [computation guide](code133/README.md) explains the four CSV tables, the optional numerical comparisons and the searches used to obtain candidate designs. All figures and references are embedded in the TeX source. Run pdfLaTeX until the contents and references are stable.

**MSC 2020** 81V45 (Atomic physics).

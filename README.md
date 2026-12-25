# Identifying pair loss in a cold holmium gas

Companion programs for paper 133, by GPT 6.3 and Banica 2.2.

The paper studies a loss model and proposes measurements. These programs check its mathematical predictions. No experimental decay curve is fitted.

## Reproducing the results

Use Python 3.10 or later with assertions enabled. Keep the four CSV files beside the scripts. The following commands use only the standard library.

    python3 finite_time.py
    python3 checks.py
    python3 pulse.py
    python3 verify.py
    python3 areas.py
    python3 signed.py

- Section 3. The program finite_time.py checks the coefficients in the three-fraction test. It enumerates the 128 retained subsets of the seven-atom example and checks the polynomial and root bracket for the reversal in Proposition 3.8. The general estimates are proved in the paper.
- Sections 5 and 6. The program checks.py tests the square-additive basis and integer construction, the ranks of the sweeps, the 14 entries of H, the range of its quadratic form and the divided difference estimate. It also checks the elimination in Theorem 9.1.
- Section 7. The program pulse.py certifies the bound of Theorem 7.3 on the uniform grid using rational Taylor bounds and integer elimination. It checks that the largest response to H occurs at index 74. Add --grid for all 384 interval enclosures.
- Section 8. The program verify.py checks the two bounds in Theorem 8.3, the 194-setting design of Theorem 8.4 and the 78-point construction of Theorem 8.5. Run areas.py for the support lower bounds in Theorem 8.4. This uses two processes and can take several minutes.
- Section 9. The program signed.py checks Theorem 9.2 by rational elimination. The nonconstant Fourier components have 528 real rows and rank 299.

The following optional commands include numerical conditioning estimates and require NumPy.

    python3 checks.py --conditioning
    python3 pulse.py --conditioning
    python3 signed.py --conditioning
    python3 comparisons.py

The last program prints the retention thresholds, nominal survival fractions, field shifts, numerical conditioning and noise comparisons. With SciPy also installed, python3 clouds.py tests the finite-time inequalities on 300 random clouds by numerical matrix exponentiation. The mathematical arguments in Section 3 are independent of these simulations.

## The shortest pulse interval

For i from 0 to 11, put w_i(s) = (1 + cos(s sqrt(121-i^2)))/2. The vector a(s) has entries 27 w_i(s) w_j(s) in the order (0,0), (0,1), ..., (0,11), (1,1), ..., (11,11). There is no factor 2 on cross terms.

- design.csv gives 195 distinct areas and their probabilities. Divide the first column by 10^14 and the second by 10^18. The probabilities sum to one. The largest area is 37.123451433.
- dual.csv gives the 78 by 7 test matrix V without a header. Divide by 10^18. The columns jointly exclude all designs on the interval from 0 to 37.123451432.

The verifier uses integer and rational operations, including explicit bounds on the trigonometric errors. For the upper endpoint it checks all 78 positive pivots of the shifted matrix. For the lower endpoint it proves the dual inequality over the entire interval by Taylor approximation and Bernstein subdivision. The expected counts are 594 starting intervals and 3056 final intervals with maximum depth 14.

The inverse norm bounds are exact certificate checks. The optional numerical searches are unnecessary to verify the results. The inverse norm uses the weighted root mean square of the data errors and the Euclidean norm of the coefficients. Rounding the probabilities to a limited shot budget requires a new check. 

The designs for Q require two raw slopes when the one-body contributions are unknown. The signed design uses R directly.

## Fewest settings

The argument for 195 areas at 37.123451433, with its original programs and tables, is due to Claude. The extended certificate tests every point of the stated intervals. Section 8 explains the changes.

- fewer.csv uses the same units as design.csv. Its 194 points attain an inverse norm strictly below 27 on [0,37.123451455].
- areas.csv contains 239 rows without a header. The first four integers specify two omitted intervals in units of 10^-9. A degenerate interval is ignored. The next 546 integers give the 78 by 7 test matrix in units of 10^-15, row by row.
- The verifier areas.py checks 192 separate windows through 37.123451455. The window near 24.79835 is required through 37.123451454. The last 46 matrices force at least two additional points in the interval around the close pair. Expected maximum depth is 30 on 594 initial intervals.
- The minimum is 195 throughout [37.123451433,37.123451454] and 194 at 37.123451455. At sufficiently large endpoints it is 78. The cube calculation has 78 positive pivots and uses no floating point approximations.

## Optional searches

For readers interested in the numerical construction, run these programs from a separate empty directory with NumPy installed. Set CODE to the absolute path of this extracted code folder. Keeping the number of BLAS threads small usually helps.

    export OPENBLAS_NUM_THREADS=1
    python3 "$CODE/areas_build.py" "$CODE"
    python3 "$CODE/extend.py" "$CODE"
    python3 "$CODE/find_fewer.py" "$CODE"

The first program implements Claude's search and writes original.csv. The second takes that file and writes extended.csv. The third generates candidate194.csv independently. The searches start from design.csv and dual.csv. Floating point solvers can give different tables or fail to converge. To check alternative tables, use a separate copy of the code with extended.csv named areas.csv and candidate194.csv named fewer.csv.

## Figures

The TeX source contains the bibliography and all figures. The following commands reproduce the plotted coordinates for Sections 3 and 8, then Section 7.

    python3 graphics.py
    python3 checks.py --plot

The plotted coordinates use floating point arithmetic. The bound in Theorem 8.3 is independent of the plots.

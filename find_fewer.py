"""Generate a candidate 194-point design for independent integer verification.
Usage: OPENBLAS_NUM_THREADS=1 python3 find_fewer.py FOLDER [37123451455]
FOLDER contains design.csv and dual.csv. Requires NumPy and areas_build.py. Writes candidate194.csv.
The optional integer sets the final area in units of 10^(-9).
"""
import csv
import sys
from pathlib import Path
import numpy as np
from areas_build import read, newton, der

def main(folder, end=37123451455):
    s, q, V = read(folder)
    j=int(np.argmin(q))
    print("Omitting node", j, s[j], "of weight", q[j])
    s, q = np.delete(s,j),np.delete(q,j)
    s[-1]=end/1e9
    s,q,V=newton(s,q,V,list(range(1, len(s)-1)))
    print("Total mass minus one",sum(q)-1)
    A=der(s)[0]
    print("Approximate eigenvalue margin",np.linalg.eigvalsh((A.T*q)@A/q.sum())[0]-1)
    t=[round(a*10**14) for a in s]
    t[-1]=end*10**5
    p=[round(a*10**18) for a in q/q.sum()]
    p[int(np.argmax(p))]+=10**18-sum(p)
    assert len(set(t))==len(p)==194 and min(p)>0 and sum(p)==10**18
    assert min(t)>=0 and max(t)==end*10**5
    dest=Path('candidate194.csv')
    with dest.open('w') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow(('area_times_1e14','weight_times_1e18'))
        w.writerows(zip(t,p))

if __name__=='__main__':
    main(sys.argv[1],int(sys.argv[2]) if len(sys.argv)>2 else 37123451455)

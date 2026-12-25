"""Numerical refinement of Claude's original exclusion tables.

Usage: python3 extend.py FOLDER
Reads original.csv in the current directory and design.csv and dual.csv in FOLDER.
At successive approximate maxima of the test function, solve a linearized
least squares problem for the correction to V, then round the matrix.
The output extended.csv is a candidate only. Check independently with areas.py.
"""
import sys
import areas_build as lib
import numpy as np, csv
from pathlib import Path
src=Path('original.csv')
U=37.123451455
def tables(filename):
    return [[int(x) for x in r] for r in csv.reader(open(filename))]
def peaks(V,F,intervals):
    a=lib.GRID[::4]
    hv=((F@V)**2).sum(1)
    x=a[1:-1][(hv[1:-1]>hv[:-2])&(hv[1:-1]>=hv[2:])&(hv[1:-1]>.95)]
    for _ in range(5):
        A,B,C=lib.der(x)
        h,d,c=A@V,B@V,C@V
        x-=np.clip((h*d).sum(1)/((h*c).sum(1)+(d*d).sum(1)),-.001,.001)
    x=np.r_[0,x,U]
    for lo,hi in intervals:
        if hi>lo:x=np.r_[x[(x<lo)|(x>hi)],lo,hi]
    x=x[(x>=0)&(x<=U)]
    if intervals[0][0]==0:x=x[x>0]
    if intervals[0][1]>=U-1e-12:x=x[x<U-1e-12]
    A=lib.der(np.unique(x))[0]
    h=A@V
    slack=(V*V).sum()-(h*h).sum(1)
    return slack,A,h
def adjust(row,j,goal=1.e-10):
    r=row[:4]
    if j==192:r[1]=round(U*10**9)
    intervals=[(r[0]*1.e-9,r[1]*1.e-9),(r[2]*1.e-9,r[3]*1.e-9)]
    V=np.array(row[4:]).reshape(78,7)/1e15
    for it in range(20):
        slack,A,h=peaks(V,lib.AG[::4],intervals)
        if slack.min()>=goal*.2: break
        use=slack<2e-6
        C=(2*(V-A[use,:,None]*h[use,None,:])).reshape(-1,546)
        Y=np.maximum(0,goal-slack[use])
        W=np.linalg.lstsq(C,Y,rcond=1e-8)[0].reshape(78,7)
        if np.max(abs(W))>0.001:break
        V=V+W
    if it>0 or slack.min()<0:print("adjust",j,it,slack.min(),flush=True)
    return r+np.rint(V.ravel()*1e15).astype('int64').tolist(),slack.min()

def omitted():
    # Keep the direction corresponding to the lightest node separate.
    s,q,V=lib.read(sys.argv[1])
    k=int(np.argmin(q))
    s,q=np.delete(s,k),np.delete(q,k)
    s[-1]=37.123451454
    s,q,V=lib.newton(s,q,V,list(range(1,len(s)-1)))
    return k, np.rint(V.ravel()*1e15).astype('int64').tolist()

if __name__=='__main__':
    rows=tables(src)
    k,direction=omitted()
    rows[k]=rows[k][:2]+[37123451454,37123451455]+direction
    for j in range(len(rows)):
        if j==k:continue
        rows[j],m=adjust(rows[j],j)
        if m<=1e-12:raise ArithmeticError((j,m))
    with open('extended.csv','w') as f:csv.writer(f,lineterminator='\n').writerows(rows)

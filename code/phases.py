"""Isolate all majority crossings for two player counts using the bit-flip law."""
from itertools import combinations
from math import comb
from fractions import Fraction
import sympy as sp

e = sp.Symbol('e')
p = sp.Poly(e,e)
q = 1-p


def score(k,r):
    total = sp.Poly(0,e)
    for h in range(k+1):
        positive = sp.Poly(0,e)
        for i in range(h+1):
            for j in range(k-h+1):
                if 2*(i+j)>k:
                    d=h-i+j
                    positive+=comb(h,i)*comb(k-h,j)*p**d*q**(k-d)
        total+=comb(k,h)*(positive**r+(1-positive)**r)
    return total.to_field().mul_ground(sp.Rational(1,2**k))


def phase(n,r):
    scores={k:score(k,r) for k in range(1,n+1,2)}
    pairs=list(combinations(scores,2))
    gaps=[(scores[a]-scores[b]).clear_denoms(convert=True)[1] for a,b in pairs]
    roots=sp.polys.polytools.intervals(gaps,inf=0,sup=sp.Rational(1,2),
                                        eps=sp.Rational(1,10**9),strict=True)
    assert roots[0][0]==(0,0) and roots[-1][0]==(sp.Rational(1,2),)*2
    prev=None
    for ((a,b),multiplicities),((c,_),_) in zip(roots,roots[1:]):
        assert b<c
        x=(b+c)/2
        winner=max(scores,key=lambda k:scores[k].eval(x))
        if prev is not None and winner!=prev:
            assert pairs.index(tuple(sorted([winner,prev]))) in multiplicities
            print(n,r,prev,winner,a,b,sep='\t')
        prev=winner
    return scores


def main():
    print('n\tr\tfrom_Maj\tto_Maj\tepsilon_lower\tepsilon_upper')
    scores=phase(5,11)
    phase(7,12)
    # Direct five-cube summation at flip probability 1/6.
    vals={}
    for k in (1,3,5):
        positives=[y for y in range(2**5) if bin(y & (2**k-1)).count('1')>k//2]
        den=6**5
        numerator=0
        for x in range(2**5):
            a=sum(5**(5-bin(x^y).count('1')) for y in positives)
            numerator+=a**11+(den-a)**11
        vals[k]=Fraction(numerator,32*den**11)
        assert vals[k]==scores[k].eval(sp.Rational(1,6))
    assert vals[5]>vals[3]>vals[1]
    assert vals[5]-vals[3]==Fraction(14122648246501861960392455,
                                     13054193885589584050623873024)


if __name__=='__main__':
    main()

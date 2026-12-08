"""Check the scalar estimates and test the finite-player theorem by exact convolution."""
from fractions import Fraction as Q
from math import comb, factorial, prod
from random import Random
from flint import arb, ctx

S = Q(37,40)


def ball(a):
    return arb(a.numerator)/a.denominator


def B(p):
    return Q(4*(p-1)**(p//2+1),factorial(p-2))


def remainder(r):
    return sum((B(p)*Q(prod(range(r-p+1,r-1)),r**p)
                for p in range(4,r+1,2)),Q(0))


def constants():
    s=ball(S)
    assert (1-s*s).sqrt()/s>arb(1)/3 and (1-s*s).sqrt()/s<arb(5)/12
    assert 3*S**4>2
    assert arb(1).cosh()-(s*s/2).exp()-(1-s*s)/32>arb(1)/400
    assert 1-2*(3+arb(5).sqrt())*(1-s)>(arb(9)/20)**2
    assert all((1+3*b*b)/(4*b)<S for b in (Q(9,20),Q(4,5)))
    for d in (arb(3)/50,arb(13)/100):
        assert (1-2*d)**2+8*d*d*(1/d).log()<s*s
    d=arb(3)/50
    assert arb(1).tanh()>arb(3)/4
    assert 2*((1-d)*3/4-2*d*(1/d).log())>arb(7)/10
    assert 2*(1-d-2*d*(1/d).log())>arb(7)/10
    assert (arb(18)/15).exp()*17/(16*15)<arb(1)/4
    series_bound=sum(B(p) for p in range(4,16,2))+Q(4,3)*B(16)
    assert series_bound<335 and Q(335,32**2)<Q(14,25)
    finite=max((remainder(r),r) for r in range(2,32))
    assert finite[0]<Q(14,25)
    assert Q(7,10)-Q(14,25)-Q(1,8)>Q(1,200)
    print('near_case_finite_max',finite[1],finite[0],sep='\t')
    print('tail_series_upper',16,series_bound,sep='\t')


def examples():
    rng=Random(164331)
    for n in (3,5,7):
        size=1<<n
        tested=0
        for table in (range(1<<(size//2)) if n==3 else
                      [rng.getrandbits(size//2) for _ in range(64)]):
            signs=[2*((table>>x)&1)-1 for x in range(size//2)]
            signs += [-v for v in reversed(signs)]
            # Include perturbations of a dictator close to the equality case.
            if n>3 and tested%3==0:
                signs=[2*(x&1)-1 for x in range(size)]
                patches=1+tested%5
                for x in rng.sample(range(size//2),patches):
                    signs[x]*=-1
                    signs[size-1-x]*=-1
            d=Q(min(sum(a!=(sgn if x&(1<<i) else -sgn) for x,a in enumerate(signs))
                    for sgn in (-1,1) for i in range(n)),size)
            for r,c in ((4,Q(1)),(7,Q(1)),(14,Q(3,4)),(35,Q(1))):
                rho=c/r
                a,b=rho.numerator,rho.denominator
                bias=signs.copy()
                for i in range(n):
                    step=1<<i
                    for x in range(size):
                        if x&step:continue
                        y=x|step
                        u,v=bias[x],bias[y]
                        bias[x]=(b+a)*u+(b-a)*v
                        bias[y]=(b-a)*u+(b+a)*v
                den=(2*b)**n
                value=Q(sum((den+v)**r for v in bias),size*den**r)
                dictator=((1+rho)**r+(1-rho)**r)/2
                assert dictator-value >= Q(r-1,r)*d*c*c/200
            tested+=1
        print('convolved_tables',n,tested,sep='\t')


if __name__=='__main__':
    ctx.prec=150
    constants()
    examples()
    # The signs on majorities of three have biases (3 rho-rho^3)/2
    # or (rho+rho^3)/2 in absolute value, with probabilities 1/4 and 3/4.
    r,a,b=10000,17,80000
    den=2*b**3
    def pair(z):
        return (den+z)**r+(den-z)**r
    gap=pair(3*a*b*b-a**3)+3*pair(a*b*b+a**3)-4*pair(2*a*b*b)
    scaled_floor=10**9*gap//(8*den**r)
    assert scaled_floor>10**6
    print('three_bit_gain_times_1e9_floor',r,scaled_floor,sep='\t')

"""Bounded Q-DeepIRT attempt-level Bayesian inference (no model training)."""
import numpy as np
from scipy.special import expit
from scipy.optimize import minimize
from scipy.linalg import solveh_banded


def design(q, difficulty, scale, bias):
    q = np.asarray(q, dtype=np.float64)
    b = np.asarray(difficulty, dtype=np.float64)
    if q.ndim != 2 or q.shape != b.shape or not np.isfinite(b).all():
        raise ValueError("Invalid Q/difficulty")
    x = scale*q/np.maximum(q.sum(axis=1, keepdims=True), 1.)
    return x, float(bias)-(x*b).sum(axis=1)


def ar_precision(n, rho, variance):
    # h[0] ~ N(0, variance), h[t] | h[t-1] ~ N(rho*h[t-1], variance)
    if n < 1 or not 0 <= rho < 1 or variance <= 0:
        raise ValueError("Invalid AR parameters")
    diag = np.ones(n)/variance
    diag[:-1] += rho*rho/variance
    off = np.full(n-1, -rho/variance)
    return diag, off


def fit(x, offset, y, mu, cov=None, rho=None, fast_var=.25, maxiter=150):
    """Conditional MAP given an attempt. No label from a later attempt.
    cov=None gives box-constrained MLE. Gaussian covariance approximation is
    local/untruncated and can be unreliable at a [0,1] boundary.
    """
    x, offset, y, mu = map(lambda a: np.asarray(a, dtype=np.float64),
                           (x, offset, y, mu))
    n,k=x.shape
    if n==0 or y.shape!=(n,) or offset.shape!=(n,) or mu.shape!=(k,):
        raise ValueError("Invalid attempt shapes")
    if not all(np.isfinite(a).all() for a in (x,offset,y,mu)) or not np.isin(y,[0,1]).all():
        raise ValueError("Nonfinite/invalid input")
    precision=np.zeros((k,k)) if cov is None else np.linalg.inv(cov)
    fast=rho is not None
    if fast:
        diag,off=ar_precision(n,rho,fast_var)
    def objective(v):
        a=v[:k]*.1; delta=a-mu
        z=x@a+offset
        if fast: z=z+v[k:]
        p=expit(z); res=p-y
        loss=np.logaddexp(0,z)-y*z
        grad=.1*(x.T@res+precision@delta)
        value=loss.sum()+.5*delta@precision@delta
        if fast:
            h=v[k:]
            ph=diag*h
            ph[:-1]+=off*h[1:]
            ph[1:]+=off*h[:-1]
            value+=.5*h@ph
            grad=np.r_[grad,res+ph]
        return float(value),grad
    initial=np.r_[10*np.clip(mu,0,1),np.zeros(n)] if fast else 10*np.clip(mu,0,1)
    bounds=[(0.,10.)]*k+([(None,None)]*n if fast else [])
    result=minimize(objective,initial,jac=True,bounds=bounds,method="L-BFGS-B",
                    options=dict(maxiter=maxiter,ftol=1e-9,gtol=1e-5))
    if not result.success:
        raise RuntimeError("Attempt optimization failed: "+str(result.message))
    a=.1*result.x[:k]; h=result.x[k:] if fast else np.zeros(n)
    p=expit(x@a+offset+h); w=p*(1-p)
    info=x.T@(w[:,None]*x)
    effective=info.copy()
    if fast:
        # Schur complement: marginalize local fast-state uncertainty in
        # the joint Gaussian approximation, without constructing NxN Hessian.
        band=np.zeros((2,n))
        band[0]=diag+w
        band[1,:-1]=off
        cross=w[:,None]*x
        solved=cross/(diag+w)[:,None] if n==1 else solveh_banded(band,cross,lower=True)
        effective-=cross.T@solved
    effective=(effective+effective.T)/2
    posterior=None if cov is None else np.linalg.inv(precision+effective)
    return dict(ability=a,cov=posterior,fast=h,info=effective,
                boundary=int(((a<1e-7)|(a>1-1e-7)).sum()),loss=float(result.fun))


def causal_fast(x, offset, y, mu, rho, variance):
    """Approximate scalar online Laplace filter, slow mean held fixed.
    Predictions precede current response; no smoothed h is used for scoring."""
    m=0.; v=variance
    out=np.empty(len(y))
    for i,z in enumerate(x@mu+offset):
        out[i]=expit(z+m)
        a=m
        for _ in range(30):
            p=expit(z+a)
            step=(p-y[i]+(a-m)/v)/(p*(1-p)+1/v)
            a-=step
            if abs(step)<1e-8: break
        post=1/(1/v+expit(z+a)*(1-expit(z+a)))
        m=rho*a
        v=rho*rho*post+variance
    return out

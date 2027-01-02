"""Synthetic numerical tests; run without a checkpoint or PyTorch."""
import unittest
import numpy as np
from scipy.special import expit
from attempt_bayes import design, fit, ar_precision, causal_fast


class BayesianAttempt(unittest.TestCase):
    def setUp(self):
        q=np.eye(9)[np.arange(60)%3]
        self.x,self.o=design(q,np.full(q.shape,.5),8.,0.)
        self.y=np.random.RandomState(42).binomial(1,expit(self.x@np.full(9,.68)+self.o))
        self.mu=np.full(9,.5)
        self.cov=np.eye(9)*.04

    def test_order_and_inactive(self):
        r=fit(self.x,self.o,self.y,self.mu,self.cov)
        rev=fit(self.x[::-1],self.o[::-1],self.y[::-1],self.mu,self.cov)
        np.testing.assert_allclose(r["ability"],rev["ability"],atol=1e-7)
        np.testing.assert_allclose(r["ability"][3:],.5)
        np.testing.assert_allclose(r["cov"][3:,3:],self.cov[3:,3:])
        self.assertTrue(np.all(np.diag(r["cov"])<=.04+1e-10))
        self.assertTrue(np.all((r["ability"]>=0)&(r["ability"]<=1)))

    def test_schur_matches_dense(self):
        r=fit(self.x,self.o,self.y,self.mu,self.cov,rho=.85,fast_var=.25)
        p=expit(self.x@r["ability"]+self.o+r["fast"])
        w=p*(1-p);d,e=ar_precision(len(w),.85,.25)
        hh=np.diag(d+w)+np.diag(e,1)+np.diag(e,-1)
        cross=self.x.T*w
        aa=np.linalg.inv(self.cov)+(self.x.T*w)@self.x
        joint=np.block([[aa,cross],[cross.T,hh]])
        np.testing.assert_allclose(r["cov"],np.linalg.inv(joint)[:9,:9],atol=1e-10)
        self.assertTrue(np.linalg.eigvalsh(r["info"]).min()>-1e-8)

    def test_causal(self):
        a=causal_fast(self.x,self.o,self.y,self.mu,.85,.25)
        y=self.y.copy();y[20:]=1-y[20:]
        b=causal_fast(self.x,self.o,y,self.mu,.85,.25)
        np.testing.assert_array_equal(a[:21],b[:21])
        self.assertTrue(np.any(a[21:]!=b[21:]))

    def test_boundaries_and_one_onset(self):
        for n in (1,30):
            x=np.ones((n,9));o=np.zeros(n);y=np.ones(n)
            for rho in (None,.85):
                r=fit(x,o,y,self.mu,self.cov,rho=rho)
                self.assertTrue(np.isfinite(r["ability"]).all())
                self.assertTrue(np.isfinite(r["cov"]).all())
        r=fit(self.x,self.o,np.ones(len(self.y)),self.mu,None)
        self.assertTrue(np.all(r["ability"][:3]>.99))

    def test_fast_uncertainty(self):
        r=fit(self.x,self.o,self.y,self.mu,self.cov,rho=.85,fast_var=.25)
        p=expit(self.x@r["ability"]+self.o+r["fast"])
        info=self.x.T@((p*(1-p))[:,None]*self.x)
        self.assertTrue(np.linalg.eigvalsh(info-r["info"]).min()>-1e-8)


if __name__=="__main__":
    unittest.main()

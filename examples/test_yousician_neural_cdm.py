"""CPU toy integration and leakage checks, run from repo root."""
import copy
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from types import SimpleNamespace
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from pykt.benchmark.context_rgcn_data import NAMES, identity
from pykt.benchmark.yousician_cdm_data import prepare
from pykt.preprocess.yousician_preprocess_kc_fmkc_standard import _events_to_event_rows
from pykt.models.neural_cdm import NeuralCDM
from compare_part_history import stream_records
from compare_neural_cdm import calibration, weighted_bce, device_preflight, check_epoch_bce, metric, make_optimizer
from sklearn.metrics import roc_auc_score
from scipy.stats import spearmanr


def fixture(root):
    users=["train0","train1","valid0","test0"]
    splits=dict(train=users[:2],valid=users[2:3],test=users[3:])
    records=[]
    prepared={}
    for u,uid in enumerate(users):
        prepared[uid]=[]
        for day in range(3):
            # Holdout query-only cold item; first day support shares training items.
            last=78 if u>=2 and day==2 else 73
            raw=dict(data=dict(pitches=[[69],[70],[71],[69],[last]],
                     strings=[[0],[5],[0],[0],[0]],duration=[10,10,30,10,50],
                     reject_reason=[(u+day)%2,1,0,1,(u+day+1)%2]))
            rec=dict(user_id=uid,play_mode="play",days_since_signup=day,session_index=0,
                     exercise_part_index=0,events_data=raw)
            records.append(rec)
            rows=_events_to_event_rows(raw,include_event_index=True)
            base=[[*kc.split("|")[2:4],str(raw["data"]["duration"][i])] for i,_,kc,_ in rows]
            for j,(_,_,_,y) in enumerate(rows):
                attrs=[*(base[j-1] if j else ["inf"]*3),*base[j],*(base[j+1] if j+1<len(base) else ["inf"]*3)]
                prepared[uid].append([attrs,identity(attrs),y])
    config=dict(dataset_format="student_fields_v1",field_names=NAMES,dpath=str(root),
                student_file="student_sequences.json",fold_file="student_fold_{fold}.json")
    (root/"student_sequences.json").write_text(json.dumps(prepared))
    (root/"student_fold_0.json").write_text(json.dumps(dict(splits=splits)))
    (root/"config.json").write_text(json.dumps(dict(yousician_context=config)))
    # Raw input is deliberately reverse chronological; canonical sorting must restore it.
    (root/"raw.json").write_text(json.dumps(records[::-1]))
    return config


class Experiment(unittest.TestCase):
    def test_numerical_stability(self):
        device_preflight(torch.device("cpu"))
        torch.manual_seed(3407)
        # Test actual default hidden widths, not just the small toy model.
        m=NeuralCDM(100,200)
        u=torch.arange(100)
        i=torch.arange(1,101)
        q=torch.ones(100,9)
        y=torch.full((100,),.8)
        n=torch.full((100,),10.)
        opt=torch.optim.Adam(m.parameters(),lr=.001)
        losses=[]
        for _ in range(25):
            opt.zero_grad()
            z=m(u,i,q)
            loss=weighted_bce(z,y,n).sum()/n.sum()
            self.assertTrue(torch.isfinite(loss).item())
            loss.backward()
            opt.step()
            losses.append(float(loss.detach()))
        self.assertLess(losses[0],.8)
        self.assertLess(losses[-1],losses[0])
        entropy=-(.8*np.log(.8)+.2*np.log(.2))
        check_epoch_bce(losses[-1],entropy)
        with self.assertRaises(FloatingPointError):
            check_epoch_bce(1e-46,entropy)

    def test_crossed_skill_recovery(self):
        # Unequal ability profiles and item difficulties on the SAME crossed
        # student/item design; one-hot Q anchors each skill. Soft rates are
        # exact synthetic Bernoulli means, not sampled/noisy labels.
        skills, users, per_skill = 9, 12, 3
        num_items = skills * per_skill
        rng = np.random.RandomState(42)
        ability = np.stack([rng.permutation(np.linspace(.08,.92,users))
                            for _ in range(skills)],axis=1)
        difficulty = np.tile([.2,.5,.8],skills)
        skill_id = np.repeat(np.arange(skills),per_skill)
        q_np = np.eye(skills,dtype=np.float32)[skill_id]
        true_z = .9 + 8*(ability[:,skill_id] - difficulty[None,:])
        target = 1/(1+np.exp(-true_z))
        u = torch.arange(users).repeat_interleave(num_items)
        item = torch.arange(1,num_items+1).repeat(users)
        q = torch.tensor(q_np).repeat(users,1)
        y = torch.tensor(target.reshape(-1),dtype=torch.float32)
        ones = torch.ones_like(y)
        q_table = torch.cat((torch.zeros(1,skills),torch.tensor(q_np)),dim=0)
        base = float(target.mean())
        base_bce = float(-base*np.log(base)-(1-base)*np.log1p(-base))

        for seed in (3407,42):
            with self.subTest(seed=seed):
                torch.manual_seed(seed)
                m = NeuralCDM(users,num_items)  # production widths
                m.set_base_rate(base)
                opt = make_optimizer(m,.001,.01)  # production defaults
                for _ in range(160):
                    opt.zero_grad()
                    loss = weighted_bce(m(u,item,q),y,ones).mean()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(m.parameters(),5.)
                    opt.step()
                with torch.no_grad():
                    z=m(u,item,q)
                    pred=z.sigmoid().numpy()
                    bce=float(weighted_bce(z,y,ones).mean())
                    learned_a=m.student.weight.sigmoid().numpy()
                    learned_d=m.difficulty.weight[1:].sigmoid().numpy()
                auc=roc_auc_score(target.reshape(-1)>.5,pred)
                a_corr=[spearmanr(ability[:,j],learned_a[:,j]).correlation for j in range(skills)]
                d_corr=[spearmanr(difficulty[j*per_skill:(j+1)*per_skill],
                         learned_d[j*per_skill:(j+1)*per_skill,j]).correlation for j in range(skills)]
                print("synthetic seed=%d BCE=%.4f baseline=%.4f AUC=%.4f std=%.4f ability_rho_min=%.3f difficulty_rho_min=%.3f" %
                      (seed,bce,base_bce,auc,pred.std(),min(a_corr),min(d_corr)),flush=True)
                self.assertLess(bce,base_bce-.08)
                self.assertGreater(auc,.93)
                self.assertGreater(pred.std(),.15)
                self.assertTrue((pred<.5).any() and (pred>.5).any())
                self.assertGreater(min(a_corr),.80)
                self.assertGreater(min(d_corr),.80)

                # Monotonicity and exact masking must survive training,
                # including multi-skill and all-inactive items.
                theta_probe = torch.zeros(3,skills,requires_grad=True)
                probe_q = torch.zeros_like(theta_probe)
                probe_q[0,0],probe_q[1,1],probe_q[1,2] = 1.,1.,1.
                probe_i = torch.tensor([1,2,3])
                m.zero_grad()
                m.logits(theta_probe,probe_i,probe_q).sum().backward()
                dg=m.difficulty.weight.grad[probe_i]
                active=probe_q.bool()
                self.assertTrue((theta_probe.grad[active]>0).all())
                self.assertTrue((dg[active]<0).all())
                self.assertTrue((theta_probe.grad[~active]==0).all())
                self.assertTrue((dg[~active]==0).all())
                legacy = m.state_dict()
                del legacy["architecture_version"]
                with self.assertRaises(RuntimeError):
                    m.load_state_dict(legacy)

                # Held-out user: calibrate only on two seen items per skill.
                # Third item is query-only for this user, but known in training.
                held_theta=np.array([.1,.9,.15,.85,.2,.8,.25,.75,.5])
                held_rate=1/(1+np.exp(-(.9+8*(held_theta[skill_id]-difficulty))))
                support_ids=[]; support_y=[]
                for j in range(skills):
                    for k in (0,1):
                        idx=j*per_skill+k
                        n=100; correct=int(round(n*held_rate[idx]))
                        support_ids.extend([idx+1]*n)
                        support_y.extend([1]*correct+[0]*(n-correct))
                s=dict(id=np.array(support_ids),y=np.array(support_y),support_end=len(support_y))
                for param in m.parameters(): param.requires_grad_(False)
                prior,cold=m.priors(q_table)
                args=SimpleNamespace(calibration_lr=.05,calibration_steps=60,
                                     calibration_l2=.001,batch_size=2048)
                theta,n=calibration(m,s,q_table,prior,args,torch.device("cpu"))
                idx=torch.arange(3,num_items+1,3)
                target_q=torch.tensor(held_rate[2::3],dtype=torch.float32)
                with torch.no_grad():
                    pre=m.logits(prior,idx,q_table[idx])
                    post=m.logits(theta,idx,q_table[idx])
                    before=float(weighted_bce(pre,target_q,torch.ones_like(target_q)).mean())
                    after=float(weighted_bce(post,target_q,torch.ones_like(target_q)).mean())
                print("held-out synthetic seed=%d prior_BCE=%.4f calibrated_BCE=%.4f" %
                      (seed,before,after),flush=True)
                self.assertEqual(n,len(support_y))
                self.assertLess(after,before-.04)
                self.assertGreater(spearmanr(held_theta,theta.sigmoid().numpy()).correlation,.80)

    def test_degenerate_metrics(self):
        y=np.array([0,1,1,1])
        p=np.array([.75,.75,.75,.75])
        v=metric(y,p,.75)
        self.assertEqual(v["predicted_positive_rate"],1.)
        self.assertEqual(v["true_positive_rate"],.75)
        self.assertEqual(v["prediction_std"],0.)
        self.assertAlmostEqual(v["auc"],.5)
        self.assertAlmostEqual(v["bce_gain"],0.)

    def test_pipeline(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            config=fixture(root)
            data=prepare(config,0,(0,0,0),1024,ROOT/"examples",root/"raw.json",stream_records)
            s=data["students"]["test0"]
            self.assertEqual(s["support_end"],4)
            self.assertEqual(len(s["y"]),12)
            self.assertTrue((s["id"][4:]==0).any())
            self.assertTrue((s["id"][:4]>0).all())
            self.assertTrue((data["q"]<=data["known"]).all())
            # Test that changing future labels cannot change adapted ability.
            m=NeuralCDM(2,len(data["seen"]),hidden=(8,4))
            for p in m.parameters(): p.requires_grad_(False)
            q=torch.tensor(np.concatenate((np.zeros((1,9)),data["q"][data["seen"]]),axis=0),dtype=torch.float32)
            prior,_=m.priors(q)
            a=SimpleNamespace(calibration_lr=.05,calibration_steps=2,calibration_l2=.001,batch_size=4)
            theta,_=calibration(m,s,q,prior,a,torch.device("cpu"))
            changed=dict(s,y=s["y"].copy())
            changed["y"][4:]=1-changed["y"][4:]
            theta2,_=calibration(m,changed,q,prior,a,torch.device("cpu"))
            torch.testing.assert_close(theta,theta2)
            with torch.no_grad():
                x=m.logits(prior,torch.tensor([1]),torch.ones((1,9)))
                y=m.logits(prior+1,torch.tensor([1]),torch.ones((1,9)))
                self.assertTrue((y>=x-1e-7).all())
            # Deliberate prepared/raw mismatch must raise.
            prepared=json.loads((root/"student_sequences.json").read_text())
            prepared["train0"][0][2]=1-prepared["train0"][0][2]
            (root/"student_sequences.json").write_text(json.dumps(prepared))
            with self.assertRaisesRegex(ValueError,"Raw/prepared event mismatch"):
                prepare(config,0,(0,0,0),1024,ROOT/"examples",root/"raw.json",stream_records)
            fixture(root)
            out=root/"out"
            cmd=[sys.executable,str(ROOT/"examples/compare_neural_cdm.py"),"--data_config",str(root/"config.json"),
                 "--raw_file",str(root/"raw.json"),"--output_dir",str(out),"--train_students","0",
                 "--valid_students","0","--test_students","0","--device","cpu","--num_epochs","2",
                 "--calibration_steps","2","--batch_size","4"]
            subprocess.run(cmd,check=True,env=dict(os.environ,OMP_NUM_THREADS="1",MKL_NUM_THREADS="1"))
            a=np.load(out/"NeuralCDM-All/test_predictions.npz")
            b=np.load(out/"NeuralCDM-Q/test_predictions.npz")
            for key in ("y","seen","cat","event","uid"):
                np.testing.assert_array_equal(a[key],b[key])
            self.assertEqual(len(a["y"]),8)
            self.assertTrue((~a["seen"]).any())
            self.assertTrue((out/"summary.csv").is_file())
            metrics=json.loads((out/"NeuralCDM-Q/metrics.json").read_text())
            self.assertIn("prediction_std",metrics["test"]["overall"])
            self.assertIn("train_prior_bce",metrics["test"]["overall"])
            self.assertTrue((out/"NeuralCDM-Q/skill_identification_audit.csv").is_file())
            protocol=json.loads((out/"protocol.json").read_text())
            self.assertEqual(protocol["architecture"],NeuralCDM.VERSION)


if __name__=="__main__":
    torch.set_num_threads(1)
    unittest.main()

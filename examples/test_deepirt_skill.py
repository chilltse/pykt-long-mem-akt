"""CPU regression: original parity, no response leakage, masking, training, raw fixture."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from pykt.models.deep_irt import DeepIRT
from pykt.models.deep_irt_skill import SkillDeepIRT,MODELS
from pykt.benchmark.context_rgcn_data import NAMES,identity
from pykt.preprocess.yousician_preprocess_kc_fmkc_standard import _events_to_event_rows
from compare_deepirt_skill import bernoulli_loss


def inputs():
    ids=torch.tensor([[1,2,3,2,1],[2,3,1,2,3]])
    y=torch.tensor([[1,0,1,0,1],[0,1,0,1,0]])
    q=torch.eye(9)[ids]
    valid=torch.ones_like(ids,dtype=torch.bool)
    return ids,y,q,valid


def fixture(root):
    users=["train0","train1","valid0","test0"]
    splits=dict(train=users[:2],valid=users[2:3],test=users[3:])
    records=[]; prepared={}
    for u,uid in enumerate(users):
        prepared[uid]=[]
        for day in range(3):
            last=78 if u>=2 and day==2 else 73
            raw=dict(data=dict(pitches=[[69],[70],[71],[69],[last]],
                strings=[[0],[5],[0],[0],[0]],duration=[10,10,30,10,50],
                reject_reason=[(u+day)%2,1,0,1,(u+day+1)%2]))
            records.append(dict(user_id=uid,play_mode="play",days_since_signup=day,
                                session_index=0,exercise_part_index=0,events_data=raw))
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
    (root/"raw.json").write_text(json.dumps(records[::-1]))


class Experiment(unittest.TestCase):
    def test_original_parity(self):
        torch.manual_seed(3407)
        old=DeepIRT(4,8,5,dropout=0).eval()
        model=SkillDeepIRT(3,"DeepIRT",8,5,dropout=0).eval()
        missing,unexpected=model.load_state_dict(old.state_dict(),strict=False)
        self.assertEqual(missing,[])
        self.assertEqual(set(unexpected),{"p_layer.weight","p_layer.bias"})
        ids,y,q,valid=inputs()
        new,_,_=model.forward_chunk(ids,y,q,valid)
        torch.testing.assert_close(new.sigmoid(),old(ids,y),atol=1e-6,rtol=1e-6)

    def test_causality_chunk_and_mask(self):
        ids,y,q,valid=inputs()
        for name in MODELS:
            with self.subTest(name=name):
                torch.manual_seed(42)
                m=SkillDeepIRT(3,name,8,5,dropout=0,ncd_hidden=(8,4)).eval()
                z,state,(a,d)=m.forward_chunk(ids,y,q,valid,details=True)
                # Entire chunk equivalence to carrying state through a boundary.
                z1,s1,_=m.forward_chunk(ids[:,:2],y[:,:2],q[:,:2],valid[:,:2])
                z2,s2,_=m.forward_chunk(ids[:,2:],y[:,2:],q[:,2:],valid[:,2:],s1)
                torch.testing.assert_close(z,torch.cat((z1,z2),dim=1))
                torch.testing.assert_close(state,s2)
                # Current and future responses never affect current prediction.
                changed=y.clone(); changed[:,2:]=1-changed[:,2:]
                zz,_,_=m.forward_chunk(ids,changed,q,valid)
                torch.testing.assert_close(z[:,:3],zz[:,:3])
                # Padding neither predicts meaningful events nor changes final state.
                pad_id=torch.zeros((2,2),dtype=torch.long)
                _,pad_state,_=m.forward_chunk(pad_id,pad_id,torch.zeros(2,2,9),
                                             torch.zeros(2,2,dtype=torch.bool),state)
                torch.testing.assert_close(state,pad_state)
                if m.vector:
                    # Swapping the current item and Q while fixing history must
                    # leave ALL nine current ability coordinates unchanged.
                    alt=ids.clone(); alt[:,2]=ids[:,2]%3+1
                    altq=q.clone(); altq[:,2]=torch.eye(9)[alt[:,2]]
                    _,_,(aa,_)=m.forward_chunk(alt,y,altq,valid,details=True)
                    torch.testing.assert_close(a[:,:3],aa[:,:3])
                    self.assertEqual(a.shape,(2,5,9))
                    self.assertEqual(d.shape,(2,5,9))
                    th=torch.full((3,9),.5,requires_grad=True)
                    di=torch.full((3,9),.5,requires_grad=True)
                    mask=torch.zeros(3,9); mask[0,0]=1; mask[1,1:3]=1
                    m.match(th,di,mask).sum().backward()
                    active=mask.bool()
                    self.assertTrue((th.grad[active]>0).all())
                    self.assertTrue((di.grad[active]<0).all())
                    self.assertTrue((th.grad[~active]==0).all())
                    self.assertTrue((di.grad[~active]==0).all())
                # Cold predictions finite, no new learned item ID.
                cold=ids.clone();cold[:,2]=0
                out,_,_=m.forward_chunk(cold,y,q,valid)
                self.assertTrue(torch.isfinite(out).all())

    def test_shared_vector_initialization(self):
        torch.manual_seed(123)
        a=SkillDeepIRT(3,"Q-DeepIRT",8,5,dropout=0).eval()
        torch.manual_seed(123)
        b=SkillDeepIRT(3,"NCD-DeepIRT",8,5,dropout=0).eval()
        for name,param in a.state_dict().items():
            torch.testing.assert_close(param,b.state_dict()[name])
        ids,y,q,valid=inputs()
        _,sa,(ta,da)=a.forward_chunk(ids,y,q,valid,details=True)
        _,sb,(tb,db)=b.forward_chunk(ids,y,q,valid,details=True)
        torch.testing.assert_close(sa,sb)
        torch.testing.assert_close(ta,tb)
        torch.testing.assert_close(da,db)

    def test_history_learnability(self):
        # Controlled history experiment: for each of the nine skills, paired
        # learners have the same item history but opposite responses. Only
        # final event is supervised; ability must vary with past responses.
        ids=torch.arange(1,10).repeat_interleave(2).unsqueeze(1).repeat(1,5)
        y=torch.arange(2).repeat(9).unsqueeze(1).repeat(1,5)
        q=torch.eye(9)[ids-1]
        valid=torch.ones_like(ids,dtype=torch.bool)
        for name in MODELS[1:]:
            torch.manual_seed(3407)
            m=SkillDeepIRT(9,name,16,12,dropout=0,ncd_hidden=(16,8))
            opt=torch.optim.Adam(m.parameters(),lr=.01)
            for step in range(100):
                opt.zero_grad()
                z,_,_=m.forward_chunk(ids,y,q,valid)
                loss=bernoulli_loss(z[:,-1],y[:,-1].float()).mean()
                if step==0: initial=float(loss.detach())
                loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),5.)
                opt.step()
            m.eval()
            with torch.no_grad():
                z,_,(a,d)=m.forward_chunk(ids,y,q,valid,details=True)
                final=float(bernoulli_loss(z[:,-1],y[:,-1].float()).mean())
            # Select each learner pair's true active skill coordinate.
            active=a[:,-1].gather(1,(ids[:,-1]-1).unsqueeze(1)).reshape(9,2)
            probs=z[:,-1].sigmoid().reshape(9,2)
            print(name,"synthetic loss",initial,"->",final,
                  "ability pair wins",int((active[:,1]>active[:,0]).sum()),flush=True)
            self.assertLess(final,initial-.2)
            self.assertTrue((probs[:,1]>probs[:,0]).all())
            self.assertTrue((active[:,1]>active[:,0]).all())

    def test_difficulty_learnability(self):
        # Each pair shares identical history and current Q but has two distinct
        # query items with opposite supervised outcomes. Thus the independent
        # ability is identical and only the difficulty can explain the ranking.
        skill=torch.arange(9).repeat_interleave(2)
        target=torch.arange(2).repeat(9)
        ids=(skill+1).unsqueeze(1).repeat(1,4)
        ids[:,-1]=10+2*skill+target
        q=torch.eye(9)[skill].unsqueeze(1).repeat(1,4,1)
        y=torch.tensor([1,0,1,0]).unsqueeze(0).repeat(18,1)
        y[:,-1]=target
        valid=torch.ones_like(ids,dtype=torch.bool)
        for name in MODELS[1:]:
            torch.manual_seed(42)
            m=SkillDeepIRT(27,name,16,12,dropout=0,ncd_hidden=(16,8))
            m.set_base_rate(.5)
            opt=torch.optim.Adam(m.parameters(),lr=.01)
            for step in range(100):
                opt.zero_grad()
                z,_,_=m.forward_chunk(ids,y,q,valid)
                loss=bernoulli_loss(z[:,-1],target.float()).mean()
                if step==0: initial=float(loss.detach())
                loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(),5.)
                opt.step()
            m.eval()
            with torch.no_grad():
                z,_,(a,d)=m.forward_chunk(ids,y,q,valid,details=True)
                final=float(bernoulli_loss(z[:,-1],target.float()).mean())
            torch.testing.assert_close(a[::2,-1],a[1::2,-1])
            difficulty=d[:,-1].gather(1,skill.unsqueeze(1)).reshape(9,2)
            print(name,"synthetic difficulty loss",initial,"->",final,
                  "difficulty pair wins",int((difficulty[:,0]>difficulty[:,1]).sum()),flush=True)
            self.assertLess(final,initial-.2)
            self.assertTrue((difficulty[:,0]>difficulty[:,1]).all())

    def test_end_to_end(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);fixture(root)
            out=root/"out"
            cmd=[sys.executable,str(ROOT/"examples/compare_deepirt_skill.py"),
                "--data_config",str(root/"config.json"),"--raw_file",str(root/"raw.json"),
                "--output_dir",str(out),"--train_students","0","--valid_students","0",
                "--test_students","0","--device","cpu","--num_epochs","2","--batch_size","2",
                "--seq_len","3","--dim_s","8","--size_m","5","--dropout","0",
                "--ncd_hidden1","8","--ncd_hidden2","4"]
            subprocess.run(cmd,check=True,env=dict(os.environ,OMP_NUM_THREADS="1",MKL_NUM_THREADS="1"))
            reference=None
            for model in MODELS:
                with np.load(out/model/"test_predictions.npz") as p:
                    self.assertEqual(len(p["y"]),8)
                    np.testing.assert_array_equal(p["event"],np.arange(4,12))
                    self.assertEqual(p["theta"].shape,(8,1 if model=="DeepIRT" else 9))
                    self.assertEqual(p["difficulty"].shape,p["theta"].shape)
                    self.assertTrue((~p["seen"]).any())
                    self.assertTrue(np.isfinite(p["p"]).all())
                    if reference is None:
                        reference={k:p[k].copy() for k in ("uid","event","cat","y","seen")}
                    else:
                        for k,v in reference.items(): np.testing.assert_array_equal(v,p[k])
            self.assertTrue((out/"summary.csv").is_file())


if __name__=="__main__":
    torch.set_num_threads(1)
    unittest.main()

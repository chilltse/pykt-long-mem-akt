"""Frozen KT checkpoint probe: part history + strictly historical score-position features.

No difficulty, no checkpoint training. Run from examples/ alongside compare_part_history.py.
"""
import argparse
import csv
import hashlib
import json
from collections import defaultdict
from itertools import groupby
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from compare_part_history import (
    ROOT, VARIANTS, stream_records, record_order, context_events,
    history_for_student as part_history, metrics, design as part_design,
)

FEATURES = [
    "part_attempt_count", "part_last_accuracy", "part_last_normal_exit",
    "position_previous_response", "position_history_accuracy",
    "position_history_count",
]
NAMES = ("raw", "calibrated", "count_last_acc", "all_three",
         "position_last_only", "position_acc_only", "position_both",
         "all_three_position_last", "all_three_position_acc", "all_three_position_both")


def position_keys(record, events):
    """Raw index + hash of static score prefix; no responses enter the hash.

    Unknown full/part flag = no positional matching. No fuzzy alignment or
    cross-part matching. Prefix permits a truncated suffix, not shifted starts.
    """
    from pykt.preprocess.yousician_preprocess_kc_fmkc_standard import _events_to_event_rows
    full = record.get("is_played_in_full")
    if type(full) is not bool:
        return [None] * len(events)
    raw = record["events_data"]
    data = json.loads(raw) if isinstance(raw, str) else raw
    inner = data.get("data", data)
    rows = _events_to_event_rows(data, include_event_index=True)
    if len(rows) != len(events) or any(row[-1] != event[-1] for row, event in zip(rows, events)):
        raise ValueError("Raw position extraction disagrees with context events")
    retained = {row[0] for row in rows}
    digest = hashlib.sha256()
    keys = []
    for i, (pitch, strings, duration) in enumerate(zip(inner["pitches"], inner["strings"], inner["duration"])):
        token = json.dumps([pitch, strings, duration], separators=(",", ":"), ensure_ascii=True)
        digest.update(token.encode("ascii") + b"\n")
        if i in retained:
            keys.append((i, digest.digest()))
    if len(keys) != len(events):
        raise ValueError("Position key count mismatch")
    return keys


def history_for_student(records, expected, event_fn=context_events, key_fn=position_keys):
    # Keep the previous no-difficulty baselines exactly as implemented.
    original = part_history(records, expected, event_fn=event_fn)
    records = sorted(records, key=record_order)
    features = np.full((len(expected), 6), np.nan)
    features[:, :3] = original
    features[:, 5] = 0
    # Latest attempt is per exercise/part/full scope; cumulative stats are per
    # matched score position. Tied attempts do not see each other.
    previous = {}
    totals = defaultdict(lambda: [0, 0])
    offset = 0
    for _, tied in groupby(records, key=lambda r: (r["days_since_signup"], r.get("session_index", 0))):
        updates = defaultdict(list)
        for rec in tied:
            events = event_fn(rec)
            if not events:
                continue
            stop = offset + len(events)
            if events != expected[offset:stop]:
                raise ValueError(f"Context alignment mismatch at {offset}")
            full = rec.get("is_played_in_full")
            if type(full) is bool:
                scope = (rec["exercise_id"], int(rec["exercise_part_index"]), full)
                keys = key_fn(rec, events)
                if len(keys) != len(events):
                    raise ValueError("Position/event length mismatch")
                observed = {}
                prior = previous.get(scope, {})
                for j, (k, event) in enumerate(zip(keys, events)):
                    if k is None:
                        continue
                    if k in observed:
                        raise ValueError("Duplicate raw position within attempt")
                    response = event[-1]
                    if response not in (0, 1):
                        raise ValueError("Expected binary response")
                    pos = offset + j
                    features[pos, 3] = prior.get(k, np.nan)
                    s, n = totals.get((scope, k), (0, 0))
                    if n:
                        features[pos, 4] = s / n
                        features[pos, 5] = n
                    observed[k] = response
                updates[scope].append(observed)
            offset = stop
        for scope, attempts in updates.items():
            # No arbitrary last attempt among same-timestamp ties.
            previous[scope] = attempts[0] if len(attempts) == 1 else {}
            for attempt in attempts:
                for k, response in attempt.items():
                    stats = totals[(scope, k)]
                    stats[0] += response
                    stats[1] += 1
    if offset != len(expected):
        raise ValueError("Position history alignment mismatch")
    return features


def load_histories(raw_path, expected):
    buckets = {uid: [] for uid in expected}
    for rec in stream_records(raw_path):
        uid = str(rec.get("user_id"))
        if uid in buckets and rec.get("play_mode") == "play":
            buckets[uid].append(rec)
    result = {}
    for uid, records in buckets.items():
        result[uid] = history_for_student(records, expected[uid])
        print(f"Aligned {uid}: {len(expected[uid])} events; matched historical positions="
              f"{int((result[uid][:,5]>0).sum())}", flush=True)
    return result


def design(p, f, name):
    base = "all_three" if name.startswith("all_three") else (
        "count_last_acc" if name == "count_last_acc" else "calibrated")
    x = part_design(p, f[:, :3], base)
    extra = []
    if name in ("position_last_only", "position_both", "all_three_position_last", "all_three_position_both"):
        extra.extend([np.nan_to_num(f[:,3], nan=.5), np.isnan(f[:,3]).astype(float)])
    if name in ("position_acc_only", "position_both", "all_three_position_acc", "all_three_position_both"):
        extra.extend([np.nan_to_num(f[:,4], nan=.5), np.isnan(f[:,4]).astype(float)])
    # Count is diagnostic/support, not an additional predictor in this ablation.
    return np.column_stack([x, *extra]) if extra else x


def groups(f):
    repeat = f[:,0] > 0
    last = f[:,3]
    acc = f[:,4]
    n = f[:,5]
    return {
        "overall": np.ones(len(f), bool),
        "first_part": ~repeat,
        "repeat_part": repeat,
        "previous_normal_exit": f[:,2] == 1,
        "previous_interrupted": f[:,2] == 0,
        "previous_exit_unknown": repeat & np.isnan(f[:,2]),
        "position_history_available": n > 0,
        "position_history_unavailable": n == 0,
        "repeat_part_position_unavailable": repeat & (n == 0),
        "position_previous_available": ~np.isnan(last),
        "position_previous_unavailable_but_history": np.isnan(last) & (n > 0),
        "position_previous_wrong": last == 0,
        "position_previous_correct": last == 1,
        "position_history_1": n == 1,
        "position_history_2plus": n >= 2,
        "position_history_acc_0": (n > 0) & (acc == 0),
        "position_history_acc_mixed": (n >= 2) & (acc > 0) & (acc < 1),
        "position_history_acc_1": (n > 0) & (acc == 1),
    }


def probe(valid, test):
    vy, vp, vf = valid
    ty, tp, tf = test
    if vf.shape != (len(vy), 6) or tf.shape != (len(ty), 6):
        raise ValueError("Feature dimensions disagree")
    if len(np.unique(vy)) != 2:
        raise ValueError("Validation must contain both response classes")
    masks = groups(tf)
    rows, fitted, preds = [], {}, {}
    for name in NAMES:
        if name == "raw":
            p = tp
        else:
            model = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=1000))
            model.fit(design(vp, vf, name), vy)
            p = model.predict_proba(design(tp, tf, name))[:,1]
            fitted[name] = dict(coef=model[-1].coef_.tolist(), intercept=model[-1].intercept_.tolist(),
                                scaler_mean=model[0].mean_.tolist(), scaler_scale=model[0].scale_.tolist())
        preds[name] = p
        for group, mask in masks.items():
            m = metrics(ty[mask], p[mask])
            rows.append(dict(model=name, group=group, **m,
                             coverage=float(mask.mean()),
                             actual_error_rate=float(1-ty[mask].mean()) if mask.any() else None))
    lookup = {(r["model"], r["group"]): r for r in rows}
    delta = []
    for name in NAMES[4:]:
        baseline = "all_three" if name.startswith("all_three") else "calibrated"
        for group in masks:
            a, b = lookup[name, group], lookup[baseline, group]
            out = dict(model=name, baseline=baseline, group=group, n=a["n"],
                       coverage=a["coverage"], actual_error_rate=a["actual_error_rate"])
            for metric in ("auc", "error_pr_auc", "acc", "logloss"):
                out["delta_"+metric] = (a[metric]-b[metric] if a[metric] is not None and b[metric] is not None else None)
            delta.append(out)
    return rows, fitted, delta, preds


def checkpoint_predictions(run, variant, raw_path, prepared_dir, require_cuda):
    import torch
    from torch.utils.data import DataLoader
    from compare_context_rgcn import graph_from_encoding, make_model
    from compare_encoder_baselines import forward_field_batch
    from pykt.benchmark.context_rgcn_data import read_selected_students, encode_field, identity, VIEWS
    from pykt.datasets.student_block_dataset import StudentBlockDataset

    if require_cuda and not torch.cuda.is_available():
        raise RuntimeError("CUDA required but unavailable")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    protocol = json.loads((run/"protocol.json").read_text())
    if protocol["args"]["dataset_name"] != "yousician_context":
        raise ValueError("Expected checkpoint from yousician_context")
    args = SimpleNamespace(**protocol["args"])
    splits = protocol["students"]
    sets = [set(splits[k]) for k in ("train","valid","test")]
    if any(not s for s in sets) or any(sets[i]&sets[j] for i in range(3) for j in range(i)):
        raise ValueError("Invalid student-disjoint checkpoint splits")
    ids = splits["valid"] + splits["test"]
    source = Path(prepared_dir or protocol["source"])
    expected = read_selected_students(source/"student_sequences.json",ids)
    for name in ("valid","test"):
        if sum(len(expected[u]) for u in splits[name]) != protocol["events"][name]:
            raise ValueError("Prepared event count differs from checkpoint protocol")
    dest = run/variant
    enc = json.loads((dest/"encoding.json").read_text())
    fields, graph_cols = VIEWS[variant]
    if enc["graph_indices"] != list(graph_cols) or len(enc["fields"]) != len(fields):
        raise ValueError("Saved encoding does not match selected variant")
    graph = graph_from_encoding(enc)
    model, params = make_model(variant,enc,graph,args,device)
    if params != json.loads((dest/"model_params.json").read_text()):
        raise ValueError("Checkpoint parameters differ from reconstructed architecture")
    model.load_state_dict(torch.load(dest/"qid_model.ckpt",map_location=device,weights_only=True))
    model.eval()
    history = load_histories(raw_path,expected)
    encoded = {}
    for uid, events in expected.items():
        encoded[uid] = dict(
            attrs=torch.tensor([[encode_field(m,row[i]) for m,i in zip(enc["fields"],fields)]
                                for row,_,_ in events],dtype=torch.long),
            pid=torch.tensor([enc["questions"].get(identity(row[i] for i in graph_cols),0)
                              for row,_,_ in events],dtype=torch.long),
            response=torch.tensor([r for _,_,r in events],dtype=torch.long),
            part_features=torch.tensor(history[uid],dtype=torch.float64))
    result = []
    for split in ("valid","test"):
        loader = DataLoader(StudentBlockDataset(encoded,splits[split],args.block_size,
                                               args.cache_blocks,shuffle=False),batch_size=None,num_workers=0)
        ys, ps, fs = [], [], []
        with torch.no_grad():
            for step,batch in enumerate(loader,1):
                p,y,_ = forward_field_batch(model,batch)
                mask = batch["loss_mask"] & (batch["response"] != -1)
                ys.append(y.cpu().numpy()); ps.append(p.cpu().numpy())
                fs.append(batch["part_features"][mask].numpy())
                if step%100 == 0:
                    print(f"{split}: {step} replay blocks",flush=True)
        y,p,f = map(np.concatenate,(ys,ps,fs))
        if len(y) != protocol["events"][split]:
            raise ValueError("Prediction count mismatch (replay/padding)")
        # Check labels and feature order against original ordered events.
        expected_y = np.concatenate([encoded[u]["response"].numpy() for u in splits[split]])
        expected_f = np.concatenate([history[u] for u in splits[split]])
        if not np.array_equal(y,expected_y) or not np.array_equal(f,expected_f,equal_nan=True):
            raise ValueError("Evaluation alignment mismatch")
        result.append((y,p,f))
        print(f"{split}: {len(y)} predictions on {device}",flush=True)
    return result, protocol


def write_csv(path, rows):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def self_test():
    def rec(t, labels, keys, exercise="a", part=0, full=False, status="succeeded"):
        return dict(days_since_signup=t, session_index=0, exercise_id=exercise,
                    exercise_part_index=part, is_played_in_full=full,
                    exit_status=status, events=[[[str(k)],str(k),y] for k,y in zip(keys,labels)],
                    keys=keys)
    a = [
        rec(1,[0,1],[0,1]),
        rec(2,[1],[0],full=True),
        rec(3,[0],[0],part=1),
        rec(4,[1],[0],exercise="b"),
        rec(5,[1],[0],status="quit"),
        rec(6,[0,0,1],[0,1,2]),
        rec(7,[1],[0]),
        rec(7,[0],[0]),
        rec(8,[1],[0]),
        rec(9,[0],[99]),  # mismatched score prefix
    ]
    ev = lambda r:r["events"]
    key = lambda r,e:r["keys"]
    expected = [e for r in a for e in ev(r)]
    f = history_for_student(a,expected,ev,key)
    np.testing.assert_equal(f[:,:3],part_history(a,expected,event_fn=ev))
    # offsets 0,1 initial; 2/3/4 independent full/part/exercise
    assert (f[:5,5] == 0).all()
    np.testing.assert_equal(f[5,3:], [0,0,1])
    np.testing.assert_equal(f[6,3:], [1,.5,2])
    np.testing.assert_equal(f[7,3:], [np.nan,1,1]) # previous attempt truncated
    np.testing.assert_equal(f[8,3:], [np.nan,np.nan,0])
    np.testing.assert_equal(f[9,3:], [0,1/3,3])
    np.testing.assert_equal(f[10,3:], f[9,3:]) # ties see same history
    np.testing.assert_equal(f[11,3:], [np.nan,2/5,5]) # tie ambiguity, cumulative valid
    np.testing.assert_equal(f[12,3:], [np.nan,np.nan,0])
    changed = [dict(r) for r in a]
    changed[-1]["events"] = [[["99"],"99",1]]
    changed_expected = [e for r in changed for e in ev(r)]
    np.testing.assert_equal(f, history_for_student(changed,changed_expected,ev,key))
    y = np.array([e[-1] for e in expected])
    p = np.linspace(.2,.8,len(y))
    rows, fits, delta, preds = probe((y,p,f),(y,p,f))
    assert len(rows) == len(NAMES)*len(groups(f))
    assert len(delta) == (len(NAMES)-4)*len(groups(f))
    assert all(np.isfinite(v).all() for v in preds.values())
    from compare_part_history import probe as old_probe
    old_rows,_ = old_probe((y,p,f[:,:3]),(y,p,f[:,:3]))
    old_lookup = {(r["model"],r["group"]):r for r in old_rows}
    for r in rows:
        k = (r["model"],r["group"])
        if k in old_lookup:
            assert all(r[m] == old_lookup[k][m] for m in ("n","auc","error_pr_auc","acc","logloss"))
    print("PASS: part baselines unchanged; scope isolation; truncated attempt; ties; causality; mismatch; subgroup metrics")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint_run",type=Path)
    parser.add_argument("--model",choices=VARIANTS,default="rgcn_3_pre")
    parser.add_argument("--raw_file",type=Path,default=ROOT/"data/yousician_full/yousician_ukulele.json")
    parser.add_argument("--prepared_dir",type=Path)
    parser.add_argument("--output_dir",type=Path,default=Path("results/part_position_history_pilot"))
    parser.add_argument("--require_cuda",action="store_true")
    parser.add_argument("--self_test",action="store_true")
    a=parser.parse_args()
    if a.self_test:
        self_test(); return
    if a.checkpoint_run is None:
        parser.error("--checkpoint_run required")
    out=a.output_dir
    # refuse even a partially existing run rather than overwriting evidence
    out.mkdir(parents=True,exist_ok=False)
    (valid,test),protocol=checkpoint_predictions(a.checkpoint_run,a.model,a.raw_file,a.prepared_dir,a.require_cuda)
    rows,fits,delta,preds=probe(valid,test)
    write_csv(out/"comparison.csv",rows)
    write_csv(out/"comparison_position_delta.csv",delta)
    for split,(y,p,f) in (("valid",valid),("test",test)):
        extras={("pred_"+name): q for name,q in preds.items()} if split=="test" else {}
        np.savez_compressed(out/f"{split}_predictions.npz",y=y,p=p,part_features=f,**extras)
    (out/"probe_protocol.json").write_text(json.dumps(dict(
        checkpoint_run=str(a.checkpoint_run.resolve()),model=a.model,raw=str(a.raw_file.resolve()),
        students=protocol["students"],checkpoint_protocol=protocol,
        calibration_split="valid",evaluation_split="test",features=FEATURES,
        history_scope=["user_id","exercise_id","exercise_part_index","is_played_in_full"],
        position_policy="raw event index plus exact static score prefix hash, no fuzzy matching",
        previous_policy="immediately previous attempt in same scope; missing if position absent or latest timestamp tied",
        cumulative_policy="all strictly earlier matched observations; no current attempt; history count diagnostic only",
        missing_policy="fill 0.5 plus missing indicator; no treatment of missing as wrong",
        difficulty=False, coefficients=fits),indent=2,allow_nan=False))
    for row in rows:
        if row["group"] in ("overall","position_history_available","position_previous_wrong","position_previous_correct"):
            print(row,flush=True)
    print("Results:",out/"comparison.csv",out/"comparison_position_delta.csv",flush=True)


if __name__=="__main__":
    main()

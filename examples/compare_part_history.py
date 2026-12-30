"""Frozen checkpoint probe for Yousician exercise-part history and optional exercise difficulty.

Run from examples/ on feature/akt_aktfm_experiment. No model retraining.
Supports both compare_context_rgcn.py and compare_context_rgcn_noid.py checkpoints.
"""
import argparse
import csv
import json
import math
import sys
from collections import defaultdict
from itertools import groupby
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score, log_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
BOUNDARY = ["inf"] * 3
BASE_VARIANTS = ("rgcn_6", "rgcn_9", "rgcn_3_pre", "rgcn_3_pre_next",
                 "rgcn_3_cur", "rgcn_3_next")
VARIANTS = tuple(base + suffix for base in BASE_VARIANTS
                 for suffix in ("", "_noid", "_noid_nodrift"))


def stream_records(path, chunk_size=1024 * 1024):
    """Stream JSON array records without installing ijson or loading the dataset."""
    decoder = json.JSONDecoder()
    with Path(path).open(encoding="utf-8") as f:
        buf, pos, eof = "", 0, False

        def refill():
            nonlocal buf, pos, eof
            part = f.read(chunk_size)
            buf, pos = buf[pos:] + part, 0
            eof = not part

        def peek():
            nonlocal pos
            while True:
                while pos < len(buf) and buf[pos].isspace():
                    pos += 1
                if pos < len(buf):
                    return buf[pos]
                if eof:
                    return ""
                refill()

        if peek() != "[":
            raise ValueError("Expected raw Yousician JSON array")
        pos += 1
        if peek() == "]":
            return
        while True:
            if peek() != "{":
                raise ValueError("Expected attempt object")
            while True:
                try:
                    record, end = decoder.raw_decode(buf, pos)
                    pos = end
                    break
                except json.JSONDecodeError:
                    if eof:
                        raise
                    refill()
            yield record
            char = peek()
            if char == "]":
                pos += 1
                if peek():
                    raise ValueError("Unexpected trailing JSON")
                return
            if char != ",":
                raise ValueError("Expected comma or end of array")
            pos += 1


def record_order(r):
    return (r["days_since_signup"], r.get("session_index", 0),
            r.get("exercise_part_index", 0))


def context_events(record):
    # Match the canonical context preprocessor exactly (including invalid-event
    # filtering and raw duration categories), not an inferred song boundary.
    from pykt.preprocess.yousician_preprocess_kc_fmkc_standard import _events_to_event_rows
    from pykt.preprocess.student_sequences import field_identity
    try:
        raw = record["events_data"]
        data = json.loads(raw) if isinstance(raw, str) else raw
        inner = data.get("data", data)
        rows = _events_to_event_rows(data, include_event_index=True)
        inner["reject_reason"]
    except (KeyError, TypeError, ValueError, AttributeError):
        return []
    base = []
    for index, _, kc, _ in rows:
        value = inner["duration"][index]
        duration = str(value) if type(value) is int and value > 0 else None
        base.append([*kc.split("|")[2:4], duration])
    events = []
    for j, (_, _, _, response) in enumerate(rows):
        attrs = [*(base[j-1] if j else BOUNDARY), *base[j],
                 *(base[j+1] if j+1 < len(base) else BOUNDARY)]
        events.append([attrs, field_identity(attrs), response])
    return events


def normal_exit(status):
    """Proxy for ordinary terminal exit, NOT verified score completion."""
    if status in ("succeeded", "failed"):
        return 1.0
    if status in ("quit", "restarted"):
        return 0.0
    return np.nan


def difficulty_level(record):
    """Static source metadata, not an empirical difficulty estimated from labels."""
    value = record.get("difficulty_level")
    if value is None:
        return np.nan
    if type(value) not in (int, float) or not math.isfinite(value) or int(value) != value or not 0 <= value <= 10:
        raise ValueError(f"Unexpected difficulty_level {value!r}; expected integer 0..10 or missing")
    return float(value)


def history_for_student(records, expected, event_fn=context_events, include_difficulty=False):
    """Past attempts only, grouped by (exercise_id, exercise_part_index).

    No filter by exit status or is_played_in_full. All retained nonempty play
    records count; last accuracy is over retained binary-labelled events.
    Identical timestamp/session ties cannot see one another.
    """
    records = sorted(records, key=record_order)
    counts, last = defaultdict(int), {}
    offset = 0
    features = np.empty((len(expected), 4 if include_difficulty else 3), dtype=np.float64)
    for _, tied in groupby(records, key=lambda r: (r["days_since_signup"], r.get("session_index", 0))):
        updates = []
        for rec in tied:
            events = event_fn(rec)
            if not events:
                continue
            exercise = rec.get("exercise_id")
            part = rec.get("exercise_part_index")
            if not isinstance(exercise, str) or not exercise:
                raise ValueError("Missing exercise_id in nonempty raw attempt")
            if type(part) not in (int, float) or not math.isfinite(part) or int(part) != part:
                raise ValueError(f"Invalid exercise_part_index {part!r}; refusing to merge unknown parts")
            key = (exercise, int(part))
            stop = offset + len(events)
            if events != expected[offset:stop]:
                raise ValueError(f"Raw/prepared context alignment mismatch at event {offset}; "
                                 "check raw source, preprocessing version and record order")
            features[offset:stop, 0] = counts[key]
            features[offset:stop, 1:3] = last.get(key, (np.nan, np.nan))
            if include_difficulty:
                features[offset:stop, 3] = difficulty_level(rec)
            updates.append((key, sum(e[2] for e in events) / len(events),
                            normal_exit(rec.get("exit_status"))))
            offset = stop
        for key, accuracy, ended in updates:
            counts[key] += 1
            last[key] = (accuracy, ended)
    if offset != len(expected):
        raise ValueError(f"Retained event count mismatch: raw={offset}, prepared={len(expected)}")
    return features


def load_histories(raw_path, expected, include_difficulty=False):
    buckets = {uid: [] for uid in expected}
    for rec in stream_records(raw_path):
        uid = str(rec.get("user_id"))
        if uid in buckets and rec.get("play_mode") == "play":
            buckets[uid].append(rec)
    features = {}
    for uid, rows in buckets.items():
        features[uid] = history_for_student(rows, expected[uid], include_difficulty=include_difficulty)
        print(f"Aligned {uid}: {len(expected[uid])} events, raw play records={len(rows)}", flush=True)
    return features


def design(p, features, variant):
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-7, 1-1e-7)
    count, acc, ended = features[:, :3].T
    columns = [np.log(p)-np.log1p(-p)]
    if variant in ("count_last_acc", "all_three", "count_last_acc_difficulty", "all_three_difficulty"):
        columns.extend([np.log1p(count), np.nan_to_num(acc, nan=0.5), np.isnan(acc).astype(float)])
    if variant in ("all_three", "all_three_difficulty"):
        # Unknown exit status or no prior attempt != observed abnormal exit.
        columns.extend([np.nan_to_num(ended, nan=0.5), np.isnan(ended).astype(float)])
    if variant in ("difficulty_only", "count_last_acc_difficulty", "all_three_difficulty"):
        if features.shape[1] != 4:
            raise ValueError("Difficulty variants require difficulty feature")
        d = features[:, 3]
        # Preserve ordered numerical difficulty; missing != level 0.
        columns.extend([np.nan_to_num(d, nan=5.0), np.isnan(d).astype(float)])
    return np.column_stack(columns)


def metrics(y, p):
    if not len(y):
        return dict(n=0, auc=None, error_pr_auc=None, acc=None, logloss=None)
    two = len(np.unique(y)) == 2
    return dict(n=int(len(y)), auc=float(roc_auc_score(y,p)) if two else None,
                error_pr_auc=float(average_precision_score(1-y,1-p)) if two else None,
                acc=float(np.mean((p>=.5)==y)),
                logloss=float(log_loss(y,np.clip(p,1e-7,1-1e-7),labels=[0,1])))


def probe(valid, test):
    vy, vp, vf = valid
    ty, tp, tf = test
    if len(np.unique(vy)) != 2:
        raise ValueError("Calibration students must contain both response classes")
    rows, fitted = [], {}
    if vf.shape[1] != tf.shape[1] or vf.shape[1] not in (3, 4):
        raise ValueError("Validation/test feature dimensions disagree")
    names = ["raw", "calibrated", "count_last_acc", "all_three"]
    if vf.shape[1] == 4:
        names += ["difficulty_only", "count_last_acc_difficulty", "all_three_difficulty"]
    groups = [("overall",np.ones(len(ty),bool)),("first_part",tf[:,0]==0),
              ("repeat_part",tf[:,0]>0),("previous_normal_exit",tf[:,2]==1),
              ("previous_interrupted",tf[:,2]==0),
              ("previous_exit_unknown", (tf[:,0]>0)&np.isnan(tf[:,2]))]
    if vf.shape[1] == 4:
        groups += [("difficulty_" + str(d), tf[:,3] == d) for d in range(11)]
        groups += [("difficulty_unknown", np.isnan(tf[:,3]))]
    for name in names:
        if name == "raw":
            p = tp
        else:
            model = make_pipeline(StandardScaler(), LogisticRegression(C=1.0,max_iter=1000))
            model.fit(design(vp,vf,name),vy)
            p = model.predict_proba(design(tp,tf,name))[:,1]
            fitted[name] = dict(coef=model[-1].coef_.tolist(), intercept=model[-1].intercept_.tolist(),
                                scaler_mean=model[0].mean_.tolist(), scaler_scale=model[0].scale_.tolist())
        for group, mask in groups:
            rows.append(dict(model=name,group=group,**metrics(ty[mask],p[mask])))
    return rows, fitted


def restore_context_checkpoint(run, variant, args, device):
    """Select the exact original model factory using saved checkpoint metadata.

    A legacy ID checkpoint has plain model params; the ID/NoID runner adds
    context_variant, use_question_id and rgcn_hidden. Never infer drift from
    a suffix alone: the saved actual drift must equal the reconstructed one.
    """
    import torch
    from compare_context_rgcn import graph_from_encoding, make_model as legacy_model
    from pykt.benchmark.context_rgcn_data import VIEWS

    dest = run / variant
    enc = json.loads((dest / "encoding.json").read_text())
    saved = json.loads((dest / "model_params.json").read_text())
    if "use_question_id" in saved:
        from compare_context_rgcn_noid import make_model, base_variant, uses_id
        base = base_variant(variant)
        if saved["context_variant"] != base or saved["use_question_id"] != uses_id(variant):
            raise ValueError("Saved ID/context metadata does not match the requested model")
        graph = graph_from_encoding(enc)
        model, params = make_model(variant, enc, graph, args, device)
        params = dict(params, rgcn_hidden=args.rgcn_hidden,
                      use_question_id=uses_id(variant), context_variant=base)
    else:
        if variant.endswith(("_noid", "_nodrift")):
            raise ValueError("NoID requires ID/NoID runner metadata")
        base = variant
        graph = graph_from_encoding(enc)
        model, params = legacy_model(variant, enc, graph, args, device)
    if params != saved:
        raise ValueError("Checkpoint parameters differ from reconstructed architecture")
    fields, graph_cols = VIEWS[base]
    if enc["graph_indices"] != list(graph_cols) or len(enc["fields"]) != len(fields):
        raise ValueError("Saved encoding does not match selected variant")
    model.load_state_dict(torch.load(dest / "qid_model.ckpt", map_location=device,
                                     weights_only=True), strict=True)
    model.eval()
    return model, enc, fields, graph_cols


def checkpoint_predictions(run, variant, raw_path, prepared_dir, require_cuda, include_difficulty=False, raw_only=False):
    import torch
    from torch.utils.data import DataLoader
    from compare_encoder_baselines import forward_field_batch
    from pykt.benchmark.context_rgcn_data import read_selected_students, encode_field, identity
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
    model, enc, fields, graph_cols = restore_context_checkpoint(run, variant, args, device)
    # Decay already performs its own strict local-history alignment. Avoid a
    # duplicate raw scan just to generate part-curve features it discards.
    history = ({uid: np.empty((len(events), 0)) for uid, events in expected.items()}
               if raw_only else load_histories(raw_path, expected, include_difficulty=include_difficulty))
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


def self_test():
    import tempfile
    def r(exercise, part, t, response, status, full=False):
        return dict(song_id="same_song", exercise_id=exercise, days_since_signup=t,
                    session_index=0, exercise_part_index=part, exit_status=status,
                    is_played_in_full=full, events=[[[exercise],exercise,response]])
    a = [r("a",0,1,0,"quit"), r("a",1,2,1,"succeeded"),
         r("b",0,3,1,"failed"), r("a",0,4,1,"failed",True),
         r("a",0,4,0,"restarted"), r("a",0,5,1,"unknown"),
         r("a",0,6,1,"succeeded"), r("a",1,7,0,"quit")]
    events = [e for row in a for e in row["events"]]
    event_fn = lambda row: row["events"]
    f = history_for_student(a,events,event_fn)
    assert f[:,0].tolist()==[0,0,0,1,1,3,4,1]
    np.testing.assert_equal(f[:,1], [np.nan,np.nan,np.nan,0,0,0,1,1])
    np.testing.assert_equal(f[:,2], [np.nan,np.nan,np.nan,0,0,0,np.nan,1])
    assert normal_exit("failed")==1 and normal_exit("restarted")==0
    assert np.isnan(normal_exit(None))
    # Current outcome and termination status may only affect later attempts.
    changed = [dict(row) for row in a]
    changed[-1].update(events=[[["a"],"a",1]], exit_status="succeeded")
    changed_events = [e for row in changed for e in row["events"]]
    np.testing.assert_equal(f,history_for_student(changed,changed_events,event_fn))
    try:
        history_for_student(a,events[::-1],event_fn)
    except ValueError:
        pass
    else:
        raise AssertionError("Expected alignment failure")
    with tempfile.TemporaryDirectory() as d:
        p=Path(d)/"raw.json"; p.write_text(json.dumps(a))
        assert list(stream_records(p,chunk_size=7)) == a
    y=np.array([e[2] for e in events]); p=np.linspace(.25,.8,len(y))
    rows,_=probe((y,p,f),(y,p,f))
    assert len(rows)==24 and all(row["n"]>=0 for row in rows)
    assert design(p,f,"all_three").shape==(len(y),6)
    # Exercise metadata is current-attempt input, not derived from future outcomes.
    for row in a:
        row["difficulty_level"] = {"a": 0, "b": 10}[row["exercise_id"]]
    a[-1].pop("difficulty_level")
    fd = history_for_student(a,events,event_fn,include_difficulty=True)
    np.testing.assert_equal(fd[:,:3], f)
    np.testing.assert_equal(fd[:,3], [0,0,10,0,0,0,0,np.nan])
    np.testing.assert_equal(design(p,fd,"difficulty_only")[:,1:],
                            [[0,0],[0,0],[10,0],[0,0],[0,0],[0,0],[0,0],[5,1]])
    np.testing.assert_equal(design(p,fd,"all_three"),design(p,f,"all_three"))
    assert design(p,fd,"all_three_difficulty").shape == (len(y),8)
    rows, fits = probe((y,p,fd),(y,p,fd))
    assert len(rows)==126 and "difficulty_only" in fits and "all_three_difficulty" in fits
    overall = {row["model"]: row for row in rows if row["group"]=="overall"}
    original = {row["model"]: row for row in probe((y,p,f),(y,p,f))[0] if row["group"]=="overall"}
    assert all(overall[k]==v for k,v in original.items())
    try:
        difficulty_level({"difficulty_level": -1})
    except ValueError:
        pass
    else:
        raise AssertionError("Invalid difficulty should fail")
    print("PASS part/arrangement isolation, mixed full flag, interrupted attempts, timestamp ties, exit missingness, causality, alignment, calibration, exercise difficulty and unchanged baselines")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint_run",type=Path,help="Existing context pilot output directory containing protocol.json")
    p.add_argument("--model",choices=VARIANTS,default="rgcn_3_pre")
    p.add_argument("--raw_file",type=Path,default=ROOT/"data/yousician_full/yousician_ukulele.json")
    p.add_argument("--prepared_dir",type=Path,help="Override checkpoint protocol source directory")
    p.add_argument("--output_dir",type=Path,default=Path("results/part_history_pilot"))
    p.add_argument("--require_cuda",action="store_true")
    p.add_argument("--include_difficulty",action="store_true",
                   help="Add original exercise difficulty_level (0..10) as an ordinal feature; compare with and without history.")
    p.add_argument("--self_test",action="store_true")
    a=p.parse_args()
    if a.self_test:
        self_test(); return
    if a.checkpoint_run is None:
        p.error("--checkpoint_run required")
    out=a.output_dir
    out.mkdir(parents=True,exist_ok=True)
    if (out/"comparison.csv").exists():
        p.error("Output already exists; choose a new --output_dir")
    (valid,test),protocol=checkpoint_predictions(a.checkpoint_run,a.model,a.raw_file,a.prepared_dir,a.require_cuda,a.include_difficulty)
    rows, fitted=probe(valid,test)
    with (out/"comparison.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    for name, (y,p,features) in (("valid",valid),("test",test)):
        np.savez_compressed(out/f"{name}_predictions.npz",y=y,p=p,part_features=features)
    (out/"probe_protocol.json").write_text(json.dumps(dict(
        checkpoint_run=str(a.checkpoint_run.resolve()),model=a.model,raw=str(a.raw_file.resolve()),
        students=protocol["students"],checkpoint_protocol=protocol,
        calibration_split="valid",evaluation_split="test",
        history_key=["user_id","exercise_id","exercise_part_index"],
        features=["part_attempt_count","part_last_accuracy","part_last_normal_exit"] +
                 (["difficulty_level"] if a.include_difficulty else []),
        difficulty_policy=({"source":"raw record difficulty_level", "encoding":"ordinal 0..10",
                            "missing":"fill 5 + missing indicator", "fit":"validation students only"}
                           if a.include_difficulty else None),
        feature_policy="prior nonempty play-mode part records, irrespective of is_played_in_full or exit status; binary retained-note accuracy; no updates within timestamp ties",
        exit_policy={"succeeded":1,"failed":1,"quit":0,"restarted":0,"unknown":None,"missing":None},
        exit_note="Normal terminal status proxy; failed need not imply full score coverage.",
        coefficients=fitted),indent=2,allow_nan=False))
    for row in rows:
        if row["group"]=="overall":
            print(row,flush=True)
    print("Results:",out/"comparison.csv",flush=True)


if __name__ == "__main__":
    main()

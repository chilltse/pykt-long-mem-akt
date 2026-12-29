"""Tiny end-to-end CPU/GPU smoke test of prepared loading, training and reports."""
import csv
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

MODELS = ("fmkc", "fmkc_full", "sum", "nonlinear", "rgcn", "rgcn_noid")


def main():
    script = Path(__file__).with_name("compare_encoder_baselines.py").resolve()
    env = dict(os.environ)
    env.setdefault("OMP_NUM_THREADS", "1")
    env.setdefault("MKL_NUM_THREADS", "1")
    with tempfile.TemporaryDirectory(prefix="akt-encoder-check-") as tmp:
        p = Path(tmp)
        a, b, c, d = ["a","x","p"], ["b","y","q"], ["a","y","p"], ["new","x","p"]

        def seq(rows):
            return [[v,"|".join(v),i%2] for i,v in enumerate(rows)]

        students = {
            "t1":seq([a,b,a,b,a,b,a]), "t2":seq([b,a,b,a,b,a]),
            "v1":seq([a,c,b,d,a]), "v2":seq([c,a,b,d,b]),
            "s1":seq([d,b,c,a,b,a]), "s2":seq([a,b,c,d,a]),
        }
        encoding = dict(field_names=["first","second","third"],
                        fields=[{"a":3,"b":4},{"x":3,"y":4},{"p":3,"q":4}],
                        questions={"a|x|p":1,"b|y|q":2})
        splits = dict(train=["t1","t2"],valid=["v1","v2"],test=["s1","s2"])
        (p/"student_sequences.json").write_text(json.dumps(students))
        (p/"student_fold_0.json").write_text(json.dumps(dict(encoding=encoding,splits=splits)))
        cfg = dict(yousician=dict(dataset_format="student_fields_v1",dpath=str(p),
                                  fold_file="student_fold_{fold}.json",
                                  student_file="student_sequences.json",folds=[0]))
        (p/"data_config.json").write_text(json.dumps(cfg))
        for drift in ("none","response"):
            out = p/drift
            cmd = [sys.executable,"-u",str(script),"--data_config",str(p/"data_config.json"),
                   "--output_dir",str(out),"--drift",drift,"--num_epochs","1",
                   "--batch_size","2","--block_size","4","--cache_blocks","1",
                   "--seq_len","4","--d_model","16","--d_ff","32","--n_blocks","1",
                   "--num_attn_heads","2","--field_dim","4","--rgcn_hidden","4",
                   "--nonlinear_hidden","8","--log_every","1"]
            subprocess.run(cmd,check=True,env=env)
            with (out/"comparison.csv").open() as stream:
                rows = list(csv.DictReader(stream))
            assert [r["model"] for r in rows] == list(MODELS)
            for model in MODELS:
                dpath = out/model
                m = json.loads((dpath/"metrics.json").read_text())
                assert m["validation"]["overall"]["events"] == 10
                assert m["test"]["overall"]["events"] == 11
                assert m["test"]["unseen_kc"]["events"] == 4
                assert m["test"]["novel_combination"]["events"] == 2
                assert m["test"]["unknown_field"]["events"] == 2
                assert (dpath/"qid_model.ckpt").is_file()
                assert "CHECKPOINT saved" in (dpath/"train.log").read_text()
                epochs = json.loads((dpath/"epoch_metrics.json").read_text())
                assert epochs[0]["supervised_events"] == 13
            print(f"PASS integration drift={drift}: 6 models, correct event counts",flush=True)
    print("PASS all integration checks",flush=True)


if __name__ == "__main__":
    main()

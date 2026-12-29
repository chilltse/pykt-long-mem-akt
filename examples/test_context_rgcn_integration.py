"""One-epoch tiny end-to-end check on the real AKT/RGCN implementation."""
import csv
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

MODELS = ("rgcn_6", "rgcn_9", "rgcn_3_pre", "rgcn_3_pre_next")
FIELDS = ("prev_frets","prev_strings","prev_duration","frets","strings","duration",
          "next_frets","next_strings","next_duration")


def main():
    a,b,c,inf = ["a","0","10"],["b","1","30"],["u","0","90"],["inf"]*3
    def sequence(items):
        rows = []
        for i,cur in enumerate(items):
            attrs = [*(items[i-1] if i else inf), *cur,
                     *(items[i+1] if i+1 < len(items) else inf)]
            rows.append([attrs,"|".join(attrs),i%2])
        return rows
    students = {"t1":sequence([a,b,a]),"t2":sequence([b,a,b,a]),
                "v1":sequence([a,c,b,a]),"s1":sequence([c,a,b,a])}
    splits = dict(train=["t1","t2"],valid=["v1"],test=["s1"])
    script = Path(__file__).with_name("compare_context_rgcn.py").resolve()
    env = dict(os.environ)
    env.setdefault("OMP_NUM_THREADS","1")
    env.setdefault("MKL_NUM_THREADS","1")
    with tempfile.TemporaryDirectory(prefix="context-rgcn-check-") as tmp:
        root = Path(tmp)
        (root/"student_sequences.json").write_text(json.dumps(students))
        (root/"student_fold_0.json").write_text(json.dumps({"splits":splits}))
        config = dict(yousician_context=dict(dataset_format="student_fields_v1",
            dpath=str(root),fold_file="student_fold_{fold}.json",field_names=FIELDS,
            student_file="student_sequences.json",folds=[0]))
        path = root/"data_config.json"
        path.write_text(json.dumps(config))
        for drift in ("none","response"):
            dest = root/drift
            subprocess.run([sys.executable,"-u",str(script),"--data_config",str(path),
                "--output_dir",str(dest),"--train_students","2","--valid_students","1",
                "--test_students","1","--num_epochs","1","--batch_size","2",
                "--block_size","4","--cache_blocks","1","--seq_len","4",
                "--d_model","16","--d_ff","32","--n_blocks","1","--num_attn_heads","2",
                "--field_dim","4","--rgcn_hidden","4","--drift",drift,"--log_every","1"],
                check=True,env=env)
            with (dest/"comparison.csv").open() as f:
                rows = list(csv.DictReader(f))
            assert [r["model"] for r in rows] == list(MODELS)
            for variant,width in zip(MODELS,[6,9,3,3]):
                m = json.loads((dest/variant/"metrics.json").read_text())
                assert m["graph_fields"] == width
                assert m["validation"]["overall"]["events"] == 4
                assert m["test"]["overall"]["events"] == 4
                assert m["test"]["unknown_field"]["events"] == 2
                e = json.loads((dest/variant/"epoch_metrics.json").read_text())
                assert e[0]["supervised_events"] == 7
                assert (dest/variant/"qid_model.ckpt").is_file()
            print(f"PASS integration drift={drift}: 4 models, correct event counts",flush=True)


if __name__ == "__main__":
    main()

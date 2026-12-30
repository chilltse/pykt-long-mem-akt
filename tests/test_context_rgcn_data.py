"""Pure-Python regression checks for subset selection and input/identity views."""
import json
import tempfile
import unittest
from pathlib import Path

from pykt.benchmark.context_rgcn_data import (
    NAMES, common_group, fit_pilot, identity, load_pilot, read_selected_students,
    select_splits, view_encoding,
)


def event(pre, cur, nxt, y):
    attrs = [*pre, *cur, *nxt]
    return attrs, identity(attrs), y


A, B, U, INF = ["a","x","10"], ["b","y","30"], ["unseen","x","90"], ["inf"]*3


class ContextPilotTest(unittest.TestCase):
    def test_stream_capped_read(self):
        students = {str(i):[event(INF,A,B,1),event(A,B,INF,0)] for i in range(9)}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"student_sequences.json"
            # Tiny chunks test chunk boundaries (including inside keys/strings).
            path.write_text(json.dumps(students,indent=2), encoding="utf-8")
            for size in (1, 7, 127, 4096):
                actual = read_selected_students(path,["2","8"],chunk_size=size)
                self.assertEqual(actual,{k:json.loads(json.dumps(students[k])) for k in ("2","8")})
            with self.assertRaises(ValueError):
                read_selected_students(path,["missing"],chunk_size=13)

    def test_subset_graph_vocabulary_and_views(self):
        students = {"t1":[event(INF,A,B,1),event(A,B,INF,0)],
                    "t2":[event(INF,B,A,0),event(B,A,INF,1)],
                    "v1":[event(INF,U,A,0)],
                    "s1":[event(INF,A,U,1)]}
        vocab, qs = fit_pilot(students,["t1","t2"])
        self.assertNotIn("unseen",vocab[0])
        self.assertNotIn("90",vocab[2])
        self.assertEqual(len(qs["cur"]),2)
        for variant, n_input, n_graph in (("rgcn_6",6,6),("rgcn_9",9,9),
                                         ("rgcn_3_pre",6,3),("rgcn_3_pre_next",9,3),
                                         ("rgcn_3_cur",3,3),("rgcn_3_next",6,3)):
            enc = view_encoding(vocab,qs,variant)
            self.assertEqual(len(enc["fields"]),n_input)
            self.assertEqual(len(enc["graph_fields"]),n_graph)
        self.assertEqual(view_encoding(vocab,qs,"rgcn_3_cur")["field_names"], list(NAMES[3:6]))
        self.assertEqual(view_encoding(vocab,qs,"rgcn_3_next")["field_names"], list(NAMES[3:9]))
        self.assertIs(view_encoding(vocab,qs,"rgcn_3_next")["questions"], qs["cur"])
        self.assertIs(view_encoding(vocab,qs,"rgcn_3_pre")["questions"],
                      view_encoding(vocab,qs,"rgcn_3_pre_next")["questions"])
        self.assertEqual(common_group(students["s1"][0][0],vocab,qs),2)
        self.assertEqual(common_group(students["t1"][0][0],vocab,qs),0)
        self.assertEqual(common_group(event(B,A,B,1)[0],vocab,qs),1)
        # Next-only change cannot affect six-field identity; no extra
        # question identity is introduced in the 3-field transition graph.
        x,y = event(INF,A,B,1),event(INF,A,U,1)
        self.assertEqual(identity(x[0][:6]),identity(y[0][:6]))
        self.assertEqual(identity(x[0][3:6]),identity(y[0][3:6]))
        self.assertNotEqual(x[1],y[1])

    def test_original_fold_split_and_30_cap(self):
        splits = dict(train=[f"t{i}" for i in range(60)],
                      valid=[f"v{i}" for i in range(10)],
                      test=[f"s{i}" for i in range(10)])
        a = select_splits(splits,30,5,5,1024)
        self.assertEqual(a,select_splits(splits,30,5,5,1024))
        self.assertEqual([len(v) for v in a.values()],[30,5,5])
        self.assertEqual(len({u for g in a.values() for u in g}),40)
        self.assertTrue(all(set(a[k]) <= set(splits[k]) for k in a))
        self.assertEqual([len(v) for v in select_splits(splits,30,0,0).values()],[30,10,10])
        full = select_splits(splits,0,0,0,1024)
        self.assertEqual([len(v) for v in full.values()],[60,10,10])
        self.assertEqual(set(full["train"]),set(splits["train"]))
        with self.assertRaises(ValueError):
            select_splits(splits,61,5,5)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/"student_fold_0.json").write_text(json.dumps({"splits":splits}))
            all_students={u:[event(INF,A,INF,1)] for g in splits.values() for u in g}
            (root/"student_sequences.json").write_text(json.dumps(all_students))
            config=dict(dataset_format="student_fields_v1", field_names=NAMES,
                        dpath=str(root),fold_file="student_fold_{fold}.json",
                        student_file="student_sequences.json")
            data, actual, _ = load_pilot(config,0,30,5,5,1024,root)
            self.assertEqual(actual,a)
            self.assertEqual(set(data),{u for g in a.values() for u in g})


if __name__ == "__main__":
    unittest.main()

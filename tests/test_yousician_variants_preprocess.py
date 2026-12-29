"""Regression tests for raw data variants; no real learner data required."""
import json
import tempfile
import unittest
from pathlib import Path

from pykt.preprocess.yousician_field_preprocess import read_students as read_legacy
from pykt.preprocess.yousician_variants_preprocess import (
    CONTEXT, FUTURE, MULTI_ERROR, error_labels, prepare_dataset, read_students,
)


def record(uid, day, reasons, timing, pitches=None, strings=None, duration=None):
    n = len(reasons)
    inner = dict(reject_reason=reasons, timing_offset=timing,
                 duration=[70] * n if duration is None else duration,
                 pitches=pitches if pitches is not None else [[69 + i] for i in range(n)],
                 strings=strings if strings is not None else [[0]] * n)
    return dict(user_id=uid, days_since_signup=day, session_index=0,
                exercise_part_index=0, play_mode="play",
                events_data=json.dumps({"data": inner}))


class VariantsTest(unittest.TestCase):
    def test_threshold_and_error_codes(self):
        for offset, expected in [(-11, 1), (-10, 0), (0, 0), (10, 0), (11, 2)]:
            self.assertEqual(error_labels(0, offset), (0, expected))
            self.assertEqual(error_labels(2, offset), (2, expected))
            for code in (5, 6, 8, 9, 10):
                self.assertEqual(error_labels(code, offset), (1, expected))
            self.assertEqual(error_labels(3, offset), (3, 3))
            for code in (4, 12, 99):
                self.assertEqual(error_labels(code, offset), (-100, -100))
        self.assertEqual(error_labels(0, None), (0, -100))
        self.assertEqual(error_labels(2, True), (2, -100))

    def test_context_and_masks(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "raw.json"
            # One inaudible middle event, plus a new record and bad timing array.
            path.write_text(json.dumps([
                record("s", 2, [0], [20]),
                record("s", 1, [0, 4, 0, 12, 3, 2], [-10, 0, 11, 0, 0, -11]),
                record("s", 3, [0, 2], [0]),
            ]))
            audit = {}
            multi = read_students(path, MULTI_ERROR, audit)["s"]
            self.assertEqual(len(multi), 9)
            self.assertEqual([e[2] for e in multi], [
                (0, 0), (-100, -100), (0, 2), (-100, -100), (3, 3),
                (2, 1), (0, 2), (0, -100), (2, -100)])
            self.assertEqual(multi[2][0][:2], multi[1][0][2:4])
            self.assertEqual(audit["inaudible_events_retained"], 2)
            self.assertEqual(audit["fully_masked_events"], 2)
            self.assertEqual(audit["partially_masked_events"], 2)
            legacy, _ = read_legacy(path)
            future = read_students(path, FUTURE)["s"]
            self.assertEqual(len(future), len(legacy["s"]))
            self.assertEqual([e[2] for e in future], [e[2] for e in legacy["s"]])
            self.assertEqual([e[0][:4] for e in future], [e[0] for e in legacy["s"]])
            for j in range(5):
                self.assertEqual(future[j][0][4:], future[j+1][0][2:4])
            for j in [5, 6, 8]:
                self.assertEqual(future[j][0][4:], ["inf", "inf"])
            self.assertEqual(future[6][0][:2], ["inf", "inf"])
            self.assertTrue(all("|".join(e[0]) == e[1] for e in future))

    def test_invalid_score_indices_do_not_shift_labels(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "raw.json"
            path.write_text(json.dumps([record("s", 1, [0, 2, 0], [0, -20, 20],
                pitches=[[69], [70], [71]], strings=[[0], [9], [0]])]))
            multi = read_students(path, MULTI_ERROR)["s"]
            future = read_students(path, FUTURE)["s"]
            self.assertEqual([e[2] for e in multi], [(0, 0), (0, 2)])
            self.assertEqual(future[0][0][4:], future[1][0][2:4])

    def test_nine_fields_duration_and_boundaries(self):
        with tempfile.TemporaryDirectory() as tmp:
            raw = Path(tmp) / "raw.json"
            raw.write_text(json.dumps([
                record("s", 2, [0], [0], duration=[90]),
                # Invalid string at index 1 is skipped by legacy parsing.
                # The duration at index 2 must not become that at index 1.
                record("s", 1, [0, 2, 4, 3], [0, -11, 0, 0],
                       strings=[[0], [9], [0], [0]],
                       duration=[10, 30, 50, None]),
            ]))
            audit = {}
            events = read_students(raw, CONTEXT, audit)["s"]
            legacy, _ = read_legacy(raw)
            self.assertEqual([x[2] for x in events], [x[2] for x in legacy["s"]])
            self.assertEqual(len(events), 4)
            self.assertTrue(all(len(x[0]) == 9 for x in events))
            self.assertEqual([x[0][5] for x in events], ["10", "50", None, "90"])
            self.assertEqual(events[0][0][:3], ["inf"] * 3)
            self.assertEqual(events[0][0][6:9], events[1][0][3:6])
            self.assertEqual(events[1][0][:3], events[0][0][3:6])
            self.assertEqual(events[1][0][6:9], events[2][0][3:6])
            self.assertEqual(events[2][0][6:9], ["inf"] * 3)
            self.assertEqual(events[3][0][:3], ["inf"] * 3)
            self.assertEqual(events[3][0][6:9], ["inf"] * 3)
            self.assertIn("|missing|", events[2][1])
            self.assertEqual(audit["invalid_duration_events"], 1)
            self.assertEqual(audit["invalid_score_events"], 1)
            self.assertEqual(audit["nonempty_context_records"], 2)

    def test_context_shared_vocab_and_base_questions(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            raw, config = root / "raw.json", root / "config.json"
            # Each student has a unique duration so held-out tokens can be checked.
            raw.write_text(json.dumps([
                record(str(i), 1, [0, 2, 0], [0, 11, 0],
                       duration=[10, 100 + i, 50])
                for i in range(8)
            ]))
            context = prepare_dataset(raw, root / CONTEXT, config, CONTEXT, 5, 1024)
            future = prepare_dataset(raw, root / FUTURE, config, FUTURE, 5, 1024)
            self.assertEqual(context["dataset_format"], "student_fields_v1")
            self.assertEqual(context["base_field_names"], ["frets", "strings", "duration"])
            self.assertEqual(context["field_group_indices"], [0, 1, 2] * 3)
            self.assertEqual(context["base_question_indices"], [3, 4, 5])
            self.assertEqual(len(context["field_names"]), 9)
            self.assertEqual(len(future["field_names"]), 6)
            for fold in range(5):
                a, b = [json.loads((root / name / f"student_fold_{fold}.json").read_text())
                        for name in (CONTEXT, FUTURE)]
                self.assertEqual(a["splits"], b["splits"])
                enc = a["encoding"]
                fields = enc["fields"]
                for i in range(3):
                    self.assertEqual(fields[i], fields[i+3])
                    self.assertEqual(fields[i+3], fields[i+6])
                    self.assertIn("inf", fields[i])
                for uid in a["splits"]["train"]:
                    self.assertIn(str(100 + int(uid)), fields[2])
                for uid in a["splits"]["valid"] + a["splits"]["test"]:
                    self.assertNotIn(str(100 + int(uid)), fields[2])
                    self.assertFalse(any(key.endswith("|" + str(100 + int(uid)))
                                         for key in enc["base_questions"]))
                self.assertEqual(enc["base_question_indices"], [3, 4, 5])
                self.assertEqual(len(enc["base_questions"]), len(a["splits"]["train"]) + 2)
            context_rows = json.loads((root / CONTEXT / "student_sequences.json").read_text())
            future_rows = json.loads((root / FUTURE / "student_sequences.json").read_text())
            for uid in context_rows:
                self.assertEqual([e[2] for e in context_rows[uid]],
                                 [e[2] for e in future_rows[uid]])

    def test_artifacts_and_splits(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            raw, config = root / "raw.json", root / "config.json"
            raw.write_text(json.dumps([record(str(i), 1, [0, 4, 2], [10, 0, -11])
                                        for i in range(8)]))
            config.write_text(json.dumps({"other": {"sentinel": 42}}))
            entries = {name: prepare_dataset(raw, root / name, config, name, 5, 1024)
                       for name in (MULTI_ERROR, FUTURE)}
            self.assertEqual(entries[MULTI_ERROR]["dataset_format"], "student_fields_multi_error_v1")
            self.assertEqual(entries[FUTURE]["dataset_format"], "student_fields_v1")
            self.assertEqual(entries[MULTI_ERROR]["ignore_index"], -100)
            self.assertEqual(entries[MULTI_ERROR]["timing_threshold_ms"], 100)
            self.assertEqual(json.loads(config.read_text())["other"], {"sentinel": 42})
            for fold in range(5):
                a, b = [json.loads((root / name / f"student_fold_{fold}.json").read_text())
                        for name in (MULTI_ERROR, FUTURE)]
                self.assertEqual(a["splits"], b["splits"])
                self.assertEqual(len(a["encoding"]["fields"]), 4)
                self.assertEqual(len(b["encoding"]["fields"]), 6)
                groups = [set(x) for x in a["splits"].values()]
                self.assertTrue(all(not groups[i] & groups[j] for i in range(3) for j in range(i)))
            multi = json.loads((root / MULTI_ERROR / "student_sequences.json").read_text())
            future = json.loads((root / FUTURE / "student_sequences.json").read_text())
            self.assertEqual(multi["0"][1][2], [-100, -100])
            self.assertEqual(future["0"][1][2], 0)


if __name__ == "__main__":
    unittest.main()

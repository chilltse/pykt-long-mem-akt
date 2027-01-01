"""Run: python examples/test_yousician_skill_profile.py"""
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pykt.benchmark.ukulele_skill_tags import SkillTagger, SKILLS, parse_event, load_chord_db, feasible_hand_interval, minimum_position_shift
from pykt.benchmark.yousician_skill_stats import Catalog, tag_record, write_reports


class SkillTests(unittest.TestCase):
    def setUp(self):
        self.t = SkillTagger()

    def event(self, f, s=(0,1,2,3), d=10):
        return parse_event(f,s,d)

    def test_open_absent(self):
        a = self.event([0,0,0,7], [3])
        b = self.event([0,0,0,7])
        self.assertEqual(a.frets, (None,None,None,7))
        self.assertEqual(self.t.profile(a).q[:2], (1,0))
        self.assertEqual(self.t.profile(b).q[:2], (0,1))
        self.assertEqual(self.t.profile(b).difficulty[3],0)

    def test_barre(self):
        for f in ([2,2,2,4],[1,1,2,3],[2,2,2,2]):
            self.assertEqual(self.t.profile(self.event(f)).barre_status,"likely")
        a = self.t.profile(self.event([0,2,2,2]))
        self.assertEqual((a.barre_status,a.q[2],a.known[2]),("optional",0,0))
        self.assertEqual(self.t.profile(self.event([2,0,2,3])).barre_status,"unlikely")

    def test_database(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)/"uke.json"
            entry = dict(frets=[3,2,1,1], fingers=[3,2,1,1], barres=[1], baseFret=2)
            path.write_text(json.dumps(dict(main=dict(strings=4),tunings=dict(standard=["G4","C4","E4","A4"]),
                                           chords={"B":[{"positions":[entry]}]})))
            db=load_chord_db(path)
            self.assertEqual(db[(2,2,3,4)],frozenset([True]))
            self.assertEqual(SkillTagger(chord_db=db).profile(self.event([2,2,3,4])).barre_source,"database")

    def test_shift_shape(self):
        a,b = self.event([2,2,2,4]),self.event([5,5,5,7])
        p=self.t.profile(b,a)
        self.assertEqual((p.difficulty[5],p.difficulty[6]),(2,0))
        self.assertEqual(p.q[5:7],(1,0))
        self.assertEqual(self.t.profile(b,a,False).known[5:8],(0,0,0))
        self.assertEqual(self.t.profile(b,self.event([0,0,0,0])).known[5],0)

    def test_shift_interval(self):
        def single(f):
            return self.event([f,0,0,0], [0])
        self.assertEqual(feasible_hand_interval(single(1)), (1,1))
        self.assertEqual(feasible_hand_interval(single(4)), (1,4))
        for f, distance in ((1,0),(3,0),(4,0),(5,1),(7,3)):
            a, b = single(1), single(f)
            self.assertEqual(minimum_position_shift(a,b), distance)
            self.assertEqual(minimum_position_shift(b,a), distance)
            p = self.t.profile(b,a)
            self.assertEqual((p.q[5],p.known[5],p.difficulty[5]),
                             (int(distance >= 1),1,distance))
        for a,b in ((single(0),single(5)),(single(5),single(0)),
                    (self.event([1,5,0,0]),single(5))):
            self.assertIsNone(minimum_position_shift(a,b))
            p = self.t.profile(b,a)
            self.assertEqual((p.q[5],p.known[5],p.difficulty[5]),(0,0,None))
        a,b=self.event([2,3,4,0]),self.event([5,6,7,0])
        self.assertEqual(minimum_position_shift(a,b),2)

    def test_context(self):
        p=self.t.from_context(["inf"]*3+["0^0^0^7","3","10"]+["inf"]*3)
        self.assertEqual(p.q[0],1)
        self.assertEqual(p.known[5:8],(0,0,0))
        self.assertEqual(p.q[8],1)

    def test_short_duration_exact(self):
        self.assertEqual(len(SKILLS), 9)
        self.assertNotIn("rapid_motor_proxy", SKILLS)
        for d, q, known in ((9,0,1),(10,1,1),(11,0,1),(30,0,1),(None,0,0)):
            p = self.t.profile(self.event([0,0,0,7], [3], d))
            self.assertEqual((len(p.q),len(p.known),len(p.difficulty)),(9,9,9))
            self.assertEqual((p.q[8],p.known[8]),(q,known))

    def test_raw_alignment_and_dedup(self):
        raw=dict(user_id="u",exercise_id="ex",exercise_part_index=0,is_played_in_full="t",
                 play_mode="play",events_data={"data":{"pitches":[[69],[71],[73]],
                 "strings":[[0],[0],[0]],"duration":[10,30,10],"reject_reason":[0,2,3]}})
        events=list(tag_record(raw,self.t))
        self.assertEqual([e.index for e in events],[0,1,2])
        self.assertEqual([e.response for e in events],[1,0,0])
        prefix=dict(raw,events_data={"data":{k:v[:2] for k,v in raw["events_data"]["data"].items()}})
        changed=dict(raw,events_data={"data":dict(raw["events_data"]["data"],reject_reason=[3,0,0])})
        altered=list(tag_record(changed,self.t))
        self.assertEqual([e.profile for e in events],[e.profile for e in altered])
        c=Catalog()
        c.add_attempt(raw,events)
        c.add_attempt(changed,altered)
        c.add_attempt(prefix,list(tag_record(prefix,self.t)))
        self.assertEqual(c.audit["retained_interactions"],8)
        self.assertEqual(c.audit["unique_scope_positions"],3)
        part=dict(raw,is_played_in_full="f")
        c.add_attempt(part,events)
        self.assertEqual(c.audit["unique_scope_positions"],6)
        with tempfile.TemporaryDirectory() as d:
            write_reports(Path(d),c)
            self.assertTrue((Path(d)/"skill_summary.csv").is_file())

    def test_invalid_gap(self):
        raw={"events_data":{"data":{"pitches":[[69],[70],[74]],"strings":[[0],[5],[0]],
                                     "duration":[10,10,10],"reject_reason":[0,2,0]}}}
        events=list(tag_record(raw,self.t))
        self.assertEqual([e.index for e in events],[0,2])
        self.assertEqual(events[1].profile.known[5:8],(0,0,0))


if __name__=="__main__":
    unittest.main()

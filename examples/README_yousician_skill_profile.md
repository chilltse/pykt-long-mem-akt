# Yousician Ukulele Skill Profile V2

Designed against branch feature/akt_aktfm_experiment. No existing scripts,
training data, checkpoints or baseline files are modified. Python 3.7+.
CPU only. Reuses canonical _events_to_event_rows and stream_records.

From repo root:
```bash
python examples/test_yousician_skill_profile.py
python examples/profile_yousician_skills.py --max_records 1000 --export_positions
python examples/profile_yousician_skills.py --export_positions
```

Default raw path: data/yousician_full/yousician_ukulele.json.
Use --raw_file for overrides, --output_dir for a fresh directory.
Optional --chord_db /path/to/chords-db/lib/ukulele.json (not bundled).
The DB uses GCEA and relative baseFret; Yousician uses AECG. DB conflicting
fingerings are unknown; geometric rule alone is a heuristic, not real fingering.

Default nine dimensions in SKILLS order: single_note, chord, barre, finger_stretch,
high_position, position_shift, chord_transition, string_crossing,
short_duration. All thresholds and the exact duration target are CLI flags.
The q bit is only positive when known. known=0 is unknown/not applicable;
don't train as a confirmed negative. Difficulty values are NOT a calibrated
scale; they have different units. Position shift is an anchor proxy, shape
effort normalizes by anchor and penalizes pressed-string changes. Crossing is
known only for adjacent single-note events. Short duration is exactly 10cs
by default (not <=10cs). Its raw difficulty remains inverse duration in Hz,
not a monotone score for the exact duration category. No rapid motor proxy.
Transitions break across skipped raw events and at attempt boundaries.

Catalogue positions are deduped within exact (exercise_id, part_index, full)
scope by raw index + SHA256 of raw static prefix. Exact truncated prefixes
dedupe; different starts/variants do not merge. Counts describe observed
score positions, not unobserved song content. Full and part scopes are never
added together as unique whole songs. Outcome counts include all retained
play interactions, including repeats. Unknown full/part scope is excluded
from catalogue but included in overall interaction stats. No train/test split
or response-based fitting; these are exploratory full-corpus statistics,
not training features. Do not tune thresholds on future held-out outcomes.

Outputs:
- skill_summary.csv: full/part deduped score profiles and interaction-weighted stats
- exercise_skill_stats.csv: per exercise and view, catalogue profile
- exercise_interaction_skill_stats.csv: per exercise and view, empirical performance
- part_skill_stats.csv: exact scope profile and attempt counts
- skill_cooccurrence.csv: joint known, joint positive, Jaccard, phi
- skill_error_reasons.csv: raw reject_reason counts and conditional fractions
- barre_audit.csv: likely/optional/unlikely by source
- protocol.json: parameters, counts, cache, semantics
- optional position_tags.jsonl.gz: score keys, q, known, raw difficulty values (no outcomes)

For model integration:
```python
from pykt.benchmark.ukulele_skill_tags import SkillTagger, SKILLS
tagger = SkillTagger()
profile = tagger.from_context(attrs) # exactly 9 fields, pre/cur/next
q, known, difficulty = profile.q, profile.known, profile.difficulty
```
Prepared context does not preserve skipped raw indices, so strict gap masking
requires tag_record on raw data. All existing model code remains unchanged.

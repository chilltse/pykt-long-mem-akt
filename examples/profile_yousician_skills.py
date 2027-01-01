"""CPU-only full-corpus catalogue and interaction skill summary. Run in examples/ or repo root."""
import argparse
import gzip
import json
import sys
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pykt.benchmark.ukulele_skill_tags import SKILLS, VERSION, SkillConfig, SkillTagger, load_chord_db
from pykt.benchmark.yousician_skill_stats import Catalog, tag_record, write_reports


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw_file", type=Path, default=ROOT/"data/yousician_full/yousician_ukulele.json")
    p.add_argument("--output_dir", type=Path)
    p.add_argument("--chord_db", type=Path, help="Optional chords-db lib/ukulele.json")
    p.add_argument("--max_records", type=int, default=0, help="0 = all raw attempts")
    p.add_argument("--log_every", type=int, default=10000)
    p.add_argument("--export_positions", action="store_true", help="Export unique score-position tags/known masks/raw difficulty values")
    p.add_argument("--skip_bad_records", action="store_true", help="Explicitly exclude malformed records and audit them")
    cfg = SkillConfig()
    for k, val in asdict(cfg).items():
        p.add_argument("--"+k, type=type(val), default=val)
    a = p.parse_args()
    if a.max_records < 0 or a.log_every < 1:
        p.error("Invalid record cap/log interval")
    config = SkillConfig(**{k:getattr(a,k) for k in asdict(cfg)})
    if any(x <= 0 for x in asdict(config).values()):
        p.error("All thresholds must be positive")
    db = load_chord_db(a.chord_db) if a.chord_db else {}
    tagger = SkillTagger(config, db)
    catalog = Catalog()
    out = (a.output_dir or ROOT/"examples/results"/("yousician_skill_profile_"+datetime.now().strftime("%Y%m%d_%H%M%S_%f"))).resolve()
    out.mkdir(parents=True, exist_ok=False)
    from compare_part_history import stream_records  # exact existing streaming reader
    print("Raw:", a.raw_file, "Output:", out, "DB voicings:", len(db), flush=True)
    sink_file = gzip.open(out/"position_tags.jsonl.gz","wt",encoding="utf-8") if a.export_positions else None
    def sink(key, event):
        p = event.profile
        sink_file.write(json.dumps(dict(exercise_id=key[0], part_index=key[1], full=key[2],
            raw_index=event.index, prefix_sha256=event.prefix.hex(), q=p.q, known=p.known, difficulty=p.difficulty,
            barre_status=p.barre_status, barre_source=p.barre_source), allow_nan=False)+"\n")
    try:
        for i, record in enumerate(stream_records(a.raw_file), 1):
            if a.max_records and i > a.max_records:
                break
            catalog.audit["raw_records"] += 1
            if record.get("play_mode") != "play":
                catalog.audit["nonplay_records"] += 1
                continue
            try:
                events = list(tag_record(record, tagger))
            except (ValueError, KeyError, TypeError, AttributeError) as ex:
                if not a.skip_bad_records:
                    raise ValueError("Malformed raw record %d (use explicit --skip_bad_records to exclude)" % i) from ex
                catalog.audit["bad_records"] += 1
                catalog.audit["bad_"+type(ex).__name__] += 1
                continue
            catalog.add_attempt(record, events, sink if sink_file else None)
            if i % a.log_every == 0:
                print("records",i,"interactions",catalog.audit["retained_interactions"],
                      "unique positions",catalog.audit["unique_scope_positions"],flush=True)
    finally:
        if sink_file:
            sink_file.close()
    write_reports(out, catalog)
    protocol = dict(version=VERSION, raw=str(a.raw_file.resolve()), configuration=asdict(config), skills=SKILLS,
                    chord_db=str(a.chord_db.resolve()) if a.chord_db else None, chord_db_voicings=len(db),
                    max_records=a.max_records, skip_bad_records=a.skip_bad_records, audit=dict(catalog.audit),
                    users=len(catalog.users), scopes=len(catalog.scopes),
                    exercises=len(set(k[0] for k in catalog.scopes)),
                    score_scope="exercise_id + exercise_part_index + exact full flag + raw index + static prefix hash",
                    position_shift="minimum distance between feasible hand-anchor intervals; unknown for all-open, infeasible span or missing adjacency",
                    timing="duration centiseconds; short_duration is exact equality to short_duration_cs; no measured IOI",
                    missing_policy="q=0/known=0 means unknown; report denominators separately",
                    cache=tagger.profile.cache_info()._asdict())
    (out/"protocol.json").write_text(json.dumps(protocol, indent=2, allow_nan=False))
    print("DONE:", out, "\n", json.dumps(protocol["audit"]),flush=True)


if __name__ == "__main__":
    main()

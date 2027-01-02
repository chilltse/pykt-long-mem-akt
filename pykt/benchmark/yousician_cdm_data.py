"""Experiment B data: original student fold, strict raw/prepared alignment, paired items."""
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from .context_rgcn_data import NAMES, identity, select_splits
from .ukulele_skill_tags import SKILLS, VERSION, SkillTagger, SkillConfig, load_chord_db
from .yousician_skill_stats import tag_record, pattern


def selected_fold(config, fold, caps, seed, examples_dir):
    if config.get("dataset_format") != "student_fields_v1" or tuple(config.get("field_names", [])) != NAMES:
        raise ValueError("Requires canonical nine-field yousician_context")
    root = Path(config["dpath"])
    if not root.is_absolute():
        root = Path(examples_dir) / root
    root = root.resolve()
    artifact = json.loads((root / config["fold_file"].format(fold=fold)).read_text())
    return root, select_splits(artifact["splits"], *caps, subset_seed=seed)


def prepared_students(config, root, selected):
    """Yield selected students one at a time; no 11M-event Python list."""
    wanted = set(selected)
    if config.get("student_index_file"):
        index = Path(config["student_index_file"])
        if not index.is_absolute():
            index = root / index
        filenames = json.loads(index.read_text())
        for uid in selected:
            yield uid, json.loads((index.parent / filenames[uid]).read_text())
        return
    decoder = json.JSONDecoder()
    with (root / config["student_file"]).open(encoding="utf-8") as f:
        buf, pos, eof = "", 0, False
        def refill():
            nonlocal buf, pos, eof
            tail = f.read(4 * 1024 * 1024)
            buf, pos, eof = buf[pos:] + tail, 0, not tail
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
        def expect(c):
            nonlocal pos
            if peek() != c:
                raise ValueError("Malformed student_sequences.json: expected " + c)
            pos += 1
        def value():
            nonlocal pos
            peek()
            while True:
                try:
                    obj, end = decoder.raw_decode(buf, pos)
                    pos = end
                    return obj
                except json.JSONDecodeError:
                    if eof:
                        raise
                    refill()
        expect("{")
        while peek() != "}":
            uid = value()
            expect(":")
            events = value()
            if uid in wanted:
                wanted.remove(uid)
                yield uid, events
                if not wanted:
                    return
            del events
            if peek() == "}":
                break
            expect(",")
    if wanted:
        raise ValueError("Missing prepared students: " + str(sorted(wanted)[:5]))


def _event_digest_update(digest, attrs, qid, y):
    if len(attrs) != 9 or y not in (0, 1) or qid != identity(attrs):
        raise ValueError("Invalid prepared event identity or response")
    digest.update(json.dumps([attrs, qid, y], separators=(",", ":"), ensure_ascii=True).encode("ascii"))
    digest.update(b"\n")


def _record_events(record, tagger):
    """Exact context fields used by benchmark, but V3 gap-aware skill profile."""
    from pykt.preprocess.yousician_preprocess_kc_fmkc_standard import _events_to_event_rows
    raw = record["events_data"]
    data = json.loads(raw) if isinstance(raw, str) else raw
    inner = data.get("data", data)
    rows = _events_to_event_rows(data, include_event_index=True)
    profiles = list(tag_record(dict(record, events_data=data), tagger))
    if len(rows) != len(profiles):
        raise ValueError("Skill tagger/canonical event count mismatch")
    base = []
    for index, _, kc, _ in rows:
        d = inner["duration"][index]
        base.append([*kc.split("|")[2:4], str(d) if type(d) is int and d > 0 else None])
    for j, (row, tagged) in enumerate(zip(rows, profiles)):
        index, _, _, y = row
        if (tagged.index, tagged.response) != (index, y):
            raise ValueError("Skill tagger/canonical event mismatch")
        attrs = [*(base[j-1] if j else ["inf"] * 3), *base[j],
                 *(base[j+1] if j+1 < len(base) else ["inf"] * 3)]
        adjacent = j > 0 and rows[j-1][0] + 1 == index
        yield attrs, identity(attrs), y, adjacent, pattern(tagged.profile)


def support_boundary(blocks, fraction):
    """Nearest desired prefix size at a complete (day,session) boundary."""
    total = sum(n for _, n in blocks)
    candidates, count = [], 0
    for j, (key, n) in enumerate(blocks):
        count += n
        if j+1 < len(blocks) and blocks[j+1][0] != key:
            candidates.append(count)
    if not candidates:
        return None
    return min(candidates, key=lambda n: (abs(n - total*fraction), n))


def prepare(config, fold, caps, seed, examples_dir, raw_file, stream_records,
            support_fraction=.3, stretch_min=2, shift_min=1, shift_hand_span=3,
            chord_db_path=None, log_every=10000):
    if VERSION != "ukulele_skill_v3":
        raise ValueError("Apply the V2-to-V3 skill patch first (requires new interval shift)")
    cfg = SkillConfig(stretch_min=stretch_min, shift_min=shift_min, shift_hand_span=shift_hand_span)
    tagger = SkillTagger(cfg, load_chord_db(chord_db_path) if chord_db_path else None)
    root, splits = selected_fold(config, fold, caps, seed, examples_dir)
    selected = [u for v in splits.values() for u in v]
    buckets = {u: [] for u in selected}
    # Temporary catalogue includes only score identities (no outcomes); learned
    # ID map will be reindexed from training users only, with cold ID=0.
    catalogue, keys, patterns = {}, [], []
    invalid = defaultdict(int)
    for i, rec in enumerate(stream_records(raw_file), 1):
        uid = str(rec.get("user_id"))
        if uid not in buckets or rec.get("play_mode") != "play":
            continue
        try:
            events = list(_record_events(rec, tagger))
        except (KeyError, TypeError, ValueError, AttributeError):
            # Same malformed-record exclusion as original preprocessing; exact
            # prepared digest checks below prevent silently losing interactions.
            invalid[uid] += 1
            continue
        if not events:
            continue
        order = (rec["days_since_signup"], rec.get("session_index", 0), rec.get("exercise_part_index", 0))
        digest = hashlib.sha256()
        ids, ys = np.empty(len(events), np.int32), np.empty(len(events), np.uint8)
        for j, (attrs, qid, y, adjacent, masks) in enumerate(events):
            _event_digest_update(digest, attrs, qid, y)
            key = identity(attrs[:6]) + "|adj=" + str(int(adjacent))
            if key not in catalogue:
                catalogue[key] = len(keys)
                keys.append(key)
                patterns.append(masks)
            idx = catalogue[key]
            if patterns[idx] != masks:
                raise ValueError("Nonconstant Q for item: " + key)
            ids[j], ys[j] = idx, y
        buckets[uid].append((order, ids, ys, digest.digest(),
                             rec.get("song_id"), rec.get("exercise_id")))
        if log_every and i % log_every == 0:
            print("Raw records scanned:", i, "catalogue items:", len(keys), flush=True)
    students = {}
    for uid, events in prepared_students(config, root, selected):
        attempts = sorted(buckets.pop(uid), key=lambda r:r[0])
        ids, ys, blocks, attempt_meta, offset = [], [], [], [], 0
        for order, item, y, expected, song, exercise in attempts:
            stop = offset+len(item)
            if stop > len(events):
                raise ValueError("Raw/prepared length mismatch: " + uid)
            digest = hashlib.sha256()
            for attrs, qid, response in events[offset:stop]:
                _event_digest_update(digest, attrs, qid, response)
            if digest.digest() != expected:
                raise ValueError("Raw/prepared event mismatch for %s at %d" % (uid, offset))
            attempt_meta.append(dict(start=offset, stop=stop, song_id=song,
                                     exercise_id=exercise, day=order[0],
                                     session=order[1], part=order[2]))
            offset = stop
            ids.append(item)
            ys.append(y)
            blocks.append((order[:2], len(item)))
        if offset != len(events) or not ids:
            raise ValueError("Raw/prepared final count mismatch for %s: %d vs %d" % (uid, offset, len(events)))
        students[uid] = dict(item=np.concatenate(ids), y=np.concatenate(ys),
                             support_end=support_boundary(blocks, support_fraction),
                             attempts=len(blocks), attempt_meta=attempt_meta)
        print("Aligned", uid, offset, "events", flush=True)
    if buckets:
        raise ValueError("Missing prepared sequences")
    # Training-only item embeddings, stable IDs. No holdout responses are used.
    seen = np.unique(np.concatenate([students[u]["item"] for u in splits["train"]]))
    # Canonical sort independent of holdout scan order.
    seen = np.array(sorted(seen, key=lambda k:keys[k]), dtype=np.int32)
    train_id = np.zeros(len(keys), np.int32)
    train_id[seen] = np.arange(1, len(seen)+1, dtype=np.int32)
    original = np.array(patterns, dtype=np.int32)
    q = ((original[:,0,None] >> np.arange(len(SKILLS))) & 1).astype(np.uint8)
    known = ((original[:,1,None] >> np.arange(len(SKILLS))) & 1).astype(np.uint8)
    if not (q <= known).all() or not q.any(axis=1).all():
        raise ValueError("Invalid positive/known skill mask")
    for uid, s in students.items():
        s["id"] = train_id[s["item"]]
    return dict(students=students, splits=splits, keys=keys, q=q, known=known,
                train_id=train_id, seen=seen, root=str(root), config=cfg,
                invalid=dict(invalid))


def aggregate(item, y):
    """Counts and fractional successes: exactly equivalent static BCE sum."""
    unique, inv = np.unique(item, return_inverse=True)
    n = np.bincount(inv)
    correct = np.bincount(inv, weights=y)
    return unique.astype(np.int64), (correct/n).astype(np.float32), n.astype(np.float32)


def training_arrays(data):
    users = data["splits"]["train"]
    cols = [[], [], [], []]
    for u, uid in enumerate(users):
        s = data["students"][uid]
        item, y, n = aggregate(s["id"], s["y"])
        if (item == 0).any():
            raise ValueError("Cold item in training")
        for dst, arr in zip(cols, (np.full(len(item), u, np.int64),item,y,n)):
            dst.append(arr)
    return tuple(np.concatenate(x) for x in cols)

"""Memory-bounded, train-subset-only data preparation for context RGCN pilots.

No PyTorch imports here. Re-use the existing fold membership, but never its
full-training vocabulary. Read only selected students into memory.
"""
import json
import random
from pathlib import Path

NAMES = ("prev_frets", "prev_strings", "prev_duration", "frets", "strings",
         "duration", "next_frets", "next_strings", "next_duration")
VARIANTS = ("rgcn_6", "rgcn_9", "rgcn_3_pre", "rgcn_3_pre_next")
# (input fields, base question graph identity fields)
VIEWS = {
    "rgcn_6": (tuple(range(6)), tuple(range(6))),
    "rgcn_9": (tuple(range(9)), tuple(range(9))),
    "rgcn_3_cur": ((3, 4, 5), (3, 4, 5)),
    "rgcn_3_next": (tuple(range(3, 9)), (3, 4, 5)),
    "rgcn_3_pre": (tuple(range(6)), (3, 4, 5)),
    "rgcn_3_pre_next": (tuple(range(9)), (3, 4, 5)),
}


def identity(values):
    return "|".join("missing" if x is None or x == "" else str(x) for x in values)


def read_selected_students(path, selected, chunk_size=4 * 1024 * 1024):
    """Parse the top-level UID -> events JSON one student at a time.

    Unlike json.load on the 11M-event file, memory is bounded by selected
    events + the largest single student + a chunk. No ijson dependency.
    """
    wanted = set(selected)
    if not wanted or chunk_size < 1:
        raise ValueError("Require selected students and positive chunk size")
    result, decoder = {}, json.JSONDecoder()
    with Path(path).open(encoding="utf-8") as stream:
        buf, pos, eof = "", 0, False

        def more():
            nonlocal buf, pos, eof
            tail = stream.read(chunk_size)
            buf, pos = buf[pos:] + tail, 0
            if not tail:
                eof = True

        def peek():
            nonlocal pos
            while True:
                while pos < len(buf) and buf[pos].isspace():
                    pos += 1
                if pos < len(buf):
                    return buf[pos]
                if eof:
                    raise ValueError("Unexpected EOF in student_sequences.json")
                more()

        def expect(char):
            nonlocal pos
            found = peek()
            if found != char:
                raise ValueError(f"Expected {char!r}, found {found!r} in {path}")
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
                    more()

        expect("{")
        if peek() != "}":
            while True:
                uid = value()
                if not isinstance(uid, str):
                    raise ValueError("Student IDs must be strings")
                expect(":")
                events = value()
                if uid in wanted:
                    if uid in result:
                        raise ValueError(f"Duplicate student {uid}")
                    if not isinstance(events, list) or not events:
                        raise ValueError(f"Missing/empty student sequence: {uid}")
                    result[uid] = events
                    if len(result) == len(wanted):
                        break
                del events
                if peek() == "}":
                    break
                expect(",")
    missing = wanted - set(result)
    if missing:
        raise ValueError(f"Missing {len(missing)} requested students: {sorted(missing)[:5]}")
    return result


def select_splits(splits, train_students=30, valid_students=5, test_students=5,
                  subset_seed=1024):
    """Existing benchmark's train shuffle + existing compare script's holdout seeds."""
    pools = {k: list(splits[k]) for k in ("train", "valid", "test")}
    sets = [set(x) for x in pools.values()]
    if any(not x for x in sets) or any(len(v) != len(set(v)) for v in pools.values()) or any(
            sets[i] & sets[j] for i in range(3) for j in range(i)):
        raise ValueError("Expected nonempty, student-disjoint original fold")
    if train_students < 0 or train_students > len(pools["train"]):
        raise ValueError(f"Requested {train_students} training students, available {len(pools['train'])}")
    pool = pools["train"]
    random.Random(subset_seed).shuffle(pool)
    out = {"train": pool[:train_students] if train_students else pool}
    for key, cap, seed in (("valid", valid_students, subset_seed),
                           ("test", test_students, subset_seed + 1)):
        if cap < 0 or cap > len(pools[key]):
            raise ValueError(f"Requested {key} cap {cap}, available {len(pools[key])}")
        out[key] = sorted(random.Random(seed).sample(pools[key], cap)) if 0 < cap < len(pools[key]) else pools[key]
    return out


def fit_pilot(students, train_ids):
    """Fit the shared three-type skill space and all question views in one pass."""
    vocab = [{"inf": 3} for _ in range(3)]
    # Boundary is a schema-known sentinel, never a free question node.
    qmaps = {"cur": {}, "pre_cur": {}, "all": {}}
    for uid in train_ids:
        for attrs, qid, response in students[uid]:
            if len(attrs) != 9 or response not in (0, 1):
                raise ValueError(f"Expected 9 fields and binary label: {uid}")
            if qid != identity(attrs):
                raise ValueError(f"Unexpected question identity in {uid}")
            for i, v in enumerate(attrs):
                d = vocab[i % 3]
                if v is not None and v != "" and v not in d:
                    d[v] = len(d) + 3
            for key, cols in (("cur", (3, 4, 5)), ("pre_cur", range(6)), ("all", range(9))):
                q = identity(attrs[i] for i in cols)
                if q not in qmaps[key]:
                    qmaps[key][q] = len(qmaps[key]) + 1
    return vocab, qmaps


def view_encoding(vocab, qmaps, variant):
    attrs, graph_cols = VIEWS[variant]
    key = {3:"cur", 6:"pre_cur", 9:"all"}[len(graph_cols)]
    return dict(field_names=[NAMES[i] for i in attrs],
                fields=[vocab[i % 3] for i in attrs],
                graph_field_names=[NAMES[i] for i in graph_cols],
                graph_fields=[vocab[i % 3] for i in graph_cols],
                graph_indices=list(graph_cols),
                questions=qmaps[key])


def encode_field(vocab, value):
    return 2 if value is None or value == "" else vocab.get(value, 1)


def common_group(attrs, vocab, qmaps):
    """Common full-nine score-context novelty taxonomy, same for all models."""
    if any(encode_field(vocab[i % 3], value) == 1 for i, value in enumerate(attrs)):
        return 2
    return int(identity(attrs) not in qmaps["all"])


def load_pilot(config, fold, train_students, valid_students, test_students, subset_seed,
               examples_dir):
    """Select from the original prepared fold; do not edit it."""
    if config.get("dataset_format") != "student_fields_v1":
        raise ValueError("Require binary student_fields_v1 context dataset")
    if tuple(config.get("field_names", [])) != NAMES:
        raise ValueError("Require the canonical nine-field yousician_context dataset")
    root = Path(config["dpath"])
    if not root.is_absolute():
        root = Path(examples_dir) / root
    root = root.resolve()
    artifact = json.loads((root / config["fold_file"].format(fold=fold)).read_text())
    splits = select_splits(artifact["splits"], train_students, valid_students, test_students, subset_seed)
    selected = [uid for group in splits.values() for uid in group]
    if "student_index_file" in config:
        index = Path(config["student_index_file"])
        if not index.is_absolute():
            index = root / index
        filenames = json.loads(index.read_text())
        students = {uid: json.loads((index.parent / filenames[uid]).read_text()) for uid in selected}
    else:
        students = read_selected_students(root / config["student_file"], selected)
    return students, splits, root

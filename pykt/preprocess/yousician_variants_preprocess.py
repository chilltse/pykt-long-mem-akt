"""Yousician variants with score-context features and explicit error labels.

The multi-error format is intentionally not accepted by the legacy binary
training loader. Its labels are independent CE targets, not binary responses.
"""
import json
import os
from collections import Counter, defaultdict
from pathlib import Path

from .student_sequences import field_identity, prepare_student_sequences
from .yousician_field_preprocess import FIELD_NAMES
from .yousician_preprocess_kc_fmkc_standard import _events_to_event_rows

MULTI_ERROR = "yousician_multi_error"
FUTURE = "yousician_future"
CONTEXT = "yousician_context"
BASE_FIELDS = ("frets", "strings", "duration")
CONTEXT_FIELDS = (
    "prev_frets", "prev_strings", "prev_duration",
    *BASE_FIELDS,
    "next_frets", "next_strings", "next_duration",
)
CONTEXT_GROUPS = BASE_FIELDS * 3
BASE_QUESTION_INDICES = (3, 4, 5)
BOUNDARY = ("inf", "inf", "inf")
FUTURE_FIELDS = (*FIELD_NAMES, "next_frets", "next_strings")
IGNORE_INDEX = -100
TIMING_THRESHOLD_CS = 10
INAUDIBLE_CODES = {4, 12}
PARTIAL_CODES = {5, 6, 8, 9, 10}
PITCH_LABELS = {"all_correct": 0, "partially_correct": 1, "all_wrong": 2, "missing": 3}
TIMING_LABELS = {"correct": 0, "early": 1, "late": 2, "missing": 3}


def error_labels(reason, timing_offset):
    """Return (pitch, timing), using -100 only for unobservable labels.

    The public data describes offset in centiseconds, negative = early.
    Unknown reject codes are conservatively ignored in both tasks. A missing
    or malformed timing measurement masks timing only; retain a known pitch
    label. A zero offset for an inaudible/missing event is never a correct onset.
    """
    if type(reason) is not int or reason in INAUDIBLE_CODES:
        return IGNORE_INDEX, IGNORE_INDEX
    if reason == 3:
        return 3, 3
    if reason == 0:
        pitch = 0
    elif reason == 2:
        pitch = 2
    elif reason in PARTIAL_CODES:
        pitch = 1
    else:
        return IGNORE_INDEX, IGNORE_INDEX
    if type(timing_offset) is not int:
        timing = IGNORE_INDEX
    elif timing_offset < -TIMING_THRESHOLD_CS:
        timing = 1
    elif timing_offset > TIMING_THRESHOLD_CS:
        timing = 2
    else:
        timing = 0
    return pitch, timing


def read_students(path, dataset_name, audit=None):
    if dataset_name not in (MULTI_ERROR, FUTURE, CONTEXT):
        raise ValueError(f"Unsupported Yousician variant: {dataset_name}")
    with open(path, encoding="utf-8") as handle:
        records = json.load(handle)
    records = [r for r in records if r.get("play_mode") == "play"]
    # Exactly the legacy student and record ordering, including stable ties.
    records.sort(key=lambda r: (str(r["user_id"]), r["days_since_signup"],
                                r.get("session_index", 0), r.get("exercise_part_index", 0)))
    students = defaultdict(list)
    counts, reasons, pitch_counts, timing_counts, binary_counts = (
        Counter() for _ in range(5))
    zero_offsets, invalid_offsets, duration_counts = Counter(), Counter(), Counter()
    for record in records:
        try:
            raw = record["events_data"]
            data = json.loads(raw) if isinstance(raw, str) else raw
            inner = data.get("data", data)
            events = _events_to_event_rows(data, include_event_index=True)
            reject = inner["reject_reason"]
        except (KeyError, TypeError, ValueError, AttributeError):
            counts["invalid_records"] += 1
            continue
        counts["valid_play_records"] += 1
        counts["invalid_score_events"] += len(reject) - len(events)
        if dataset_name == MULTI_ERROR:
            timing = inner.get("timing_offset")
            # An offset array of unequal length may be misaligned: don't guess.
            if not isinstance(timing, list) or len(timing) != len(reject):
                counts["records_with_invalid_timing_array"] += 1
                timing = None
        if dataset_name == CONTEXT:
            # Use original indices, not compact enumeration, to fetch duration.
            # Missing duration never causes a valid event or binary label to vanish.
            base_fields = []
            durations = inner["duration"]
            for index, _, kc, _ in events:
                value = durations[index]
                if type(value) is not int or value <= 0:
                    duration = None  # loader's existing MISSING category (ID 2)
                    counts["invalid_duration_events"] += 1
                else:
                    duration = str(value)  # categorical raw centiseconds
                    duration_counts[duration] += 1
                base_fields.append((*kc.split("|")[2:4], duration))
            if base_fields:
                counts["nonempty_context_records"] += 1
        for j, (index, _, kc, binary) in enumerate(events):
            attrs = kc.split("|")
            reason = reject[index]
            reasons[str(reason)] += 1
            if dataset_name == CONTEXT:
                # All three neighbours are known score attributes; no future
                # responses, timing errors or performance features are used.
                prev = base_fields[j - 1] if j else BOUNDARY
                nxt = base_fields[j + 1] if j + 1 < len(base_fields) else BOUNDARY
                attrs = [*prev, *base_fields[j], *nxt]
                identity = field_identity(attrs)
                response = binary
                binary_counts[str(binary)] += 1
            elif dataset_name == FUTURE:
                # Neighbours are score features, not future student responses.
                # Use next retained score event, just as legacy prev uses
                # the preceding retained event, and never cross a record.
                next_pair = events[j + 1][2].split("|")[2:4] if j + 1 < len(events) else ["inf", "inf"]
                attrs.extend(next_pair)
                identity = "|".join(attrs)
                response = binary
                binary_counts[str(binary)] += 1
            else:
                identity = kc
                offset = None if timing is None else timing[index]
                if type(offset) is not int:
                    invalid_offsets[str(reason)] += 1
                elif offset == 0:
                    zero_offsets[str(reason)] += 1
                response = error_labels(reason, offset)
                pitch, rhythm = response
                pitch_counts[str(pitch)] += 1
                timing_counts[str(rhythm)] += 1
                counts["fully_masked_events"] += int(pitch == rhythm == IGNORE_INDEX)
                counts["partially_masked_events"] += int((pitch == IGNORE_INDEX) != (rhythm == IGNORE_INDEX))
                counts["inaudible_events_retained"] += int(type(reason) is int and reason in INAUDIBLE_CODES)
            students[str(record["user_id"])].append((attrs, identity, response))
            counts["retained_events"] += 1
    if not students:
        raise ValueError("No valid play events")
    if audit is not None:
        audit.update(play_records=len(records), students=len(students), **dict(counts))
        audit.update(reject_reason_counts=dict(reasons))
        if dataset_name == MULTI_ERROR:
            audit.update(pitch_label_counts=dict(pitch_counts), timing_label_counts=dict(timing_counts),
                         zero_timing_offsets_by_reason=dict(zero_offsets),
                         invalid_timing_offsets_by_reason=dict(invalid_offsets))
        else:
            audit.update(binary_label_counts=dict(binary_counts))
        if dataset_name == CONTEXT:
            audit.update(duration_counts_cs=dict(duration_counts),
                         invalid_duration_events=counts["invalid_duration_events"],
                         nonempty_context_records=counts["nonempty_context_records"])
    return dict(students)


def prepare_dataset(read_file, output_dir, config_file, dataset_name,
                    kfold=5, seed=1024):
    audit = {}
    students = read_students(read_file, dataset_name, audit)
    multi_error = dataset_name == MULTI_ERROR
    context = dataset_name == CONTEXT
    fields = CONTEXT_FIELDS if context else (FIELD_NAMES if multi_error else FUTURE_FIELDS)
    entry = prepare_student_sequences(
        students, fields, output_dir, kfold, seed,
        response_schema="pitch_timing_v1" if multi_error else None,
        field_groups=CONTEXT_GROUPS if context else None,
        base_question_indices=BASE_QUESTION_INDICES if context else None)
    examples_dir = Path(__file__).resolve().parents[2] / "examples"
    entry.update(dpath=os.path.relpath(Path(output_dir).resolve(), examples_dir),
                 dataset_name=dataset_name, skipped_records=audit.get("invalid_records", 0),
                 question_identity=("kc_vector_context_v1" if context else
                                    ("kc_vector_v1" if multi_error else "kc_vector_future_v1")),
                 audit_file="preprocess_audit.json")
    if multi_error:
        entry.update(response_schema="pitch_timing_v1", response_order=["pitch", "timing"],
                     pitch_labels=PITCH_LABELS, timing_labels=TIMING_LABELS,
                     ignore_index=IGNORE_INDEX, timing_threshold_cs=TIMING_THRESHOLD_CS,
                     timing_threshold_ms=TIMING_THRESHOLD_CS * 10,
                     inaudible_reject_reasons=sorted(INAUDIBLE_CODES),
                     mask_policy="per_target_ignore_index; both_ignored_exclude_response_history")
    else:
        entry.update(response_schema="legacy_binary_v1",
                     response_policy="reject_reason_0_correct_all_others_incorrect")
    if context:
        entry.update(base_field_names=list(BASE_FIELDS), field_groups=list(CONTEXT_GROUPS),
                     field_group_indices=[0, 1, 2] * 3,
                     base_question_indices=list(BASE_QUESTION_INDICES),
                     context_offsets=[-1, -1, -1, 0, 0, 0, 1, 1, 1],
                     context_boundary_token="inf", duration_unit="centisecond",
                     duration_kind="notated_categorical",
                     context_source="score_only_within_exercise_record")
    output = Path(output_dir)
    (output / "preprocess_audit.json").write_text(json.dumps(audit, indent=2, sort_keys=True) + "\n")
    path = Path(config_file)
    config = json.loads(path.read_text()) if path.exists() else {}
    config[dataset_name] = entry
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(config, ensure_ascii=False, indent=4) + "\n")
    print(f"{dataset_name}: {json.dumps(audit, sort_keys=True)}", flush=True)
    return entry

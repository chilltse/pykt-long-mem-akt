"""Reusable student-disjoint fold preparation for categorical field sequences."""
import json
import random
from pathlib import Path


def field_identity(values):
    """Canonical identity; missing field is distinct from an exercise boundary."""
    return "|".join("missing" if v is None or v == "" else str(v) for v in values)


def fit_encoding(students, train_ids, field_names, field_groups=None,
                 base_question_indices=None):
    # 0 PAD, 1 UNK, 2 MISSING. "inf" is a known exercise-boundary token.
    # Sharing a vocabulary does not force model embedding weights to be shared.
    if field_groups is None:
        fields = [dict() for _ in field_names]
    else:
        if len(field_groups) != len(field_names):
            raise ValueError("field_groups must match field_names")
        vocab_by_group = {}
        fields = [vocab_by_group.setdefault(group, {}) for group in field_groups]
    if base_question_indices is not None:
        if not base_question_indices or any(i < 0 or i >= len(field_names)
                                            for i in base_question_indices):
            raise ValueError("Invalid base_question_indices")
    questions = {}
    base_questions = {}
    for uid in train_ids:
        for attrs, pid, _ in students[uid]:
            for mapping, value in zip(fields, attrs):
                if value is not None and value != "" and value not in mapping:
                    mapping[value] = len(mapping) + 3
            if pid not in questions:
                questions[pid] = len(questions) + 1
                if base_question_indices is not None:
                    # A new context identity determines a new or known base
                    # question. No need to derive it for every repeated event.
                    base = field_identity(attrs[i] for i in base_question_indices)
                    if base not in base_questions:
                        base_questions[base] = len(base_questions) + 1
    encoding = {"field_names": list(field_names), "fields": fields, "questions": questions}
    if field_groups is not None:
        encoding["field_groups"] = list(field_groups)
    if base_question_indices is not None:
        encoding.update(base_question_indices=list(base_question_indices),
                        base_questions=base_questions)
    return encoding

def prepare_student_sequences(students, field_names, output_dir, kfold=5, seed=1024,
                              test_fraction=0.2, response_schema=None, field_groups=None,
                              base_question_indices=None):
    """Input: uid -> ordered (field_values, question_identity, response) events.

    For pitch_timing_v1, response is [pitch_label, timing_label] with -100 ignored.
    Persist canonical events and a vocabulary fitted on each fold's training
    students. Validation/test identities never contribute to that vocabulary.
    """
    ids = sorted(students)
    lengths = [len(events) for events in students.values()]
    event_count = sum(lengths)
    print(f'Loaded students: {len(ids)}, interactions: {event_count}, KC fields: {len(field_names)}',
          flush=True)
    if event_count and response_schema is None:
        correct = sum(response for events in students.values() for _, _, response in events)
        print(f'Sequence length min/mean/max: {min(lengths)}/{event_count / len(ids):.2f}/{max(lengths)}; '
              f'correct: {correct}, incorrect: {event_count - correct}, '
              f'correct rate: {correct / event_count:.2%}', flush=True)
    if not 0 < test_fraction < 1 or kfold < 2:
        raise ValueError("Require 0 < test_fraction < 1 and kfold >= 2")
    random.Random(seed).shuffle(ids)
    n_test = max(1, int(len(ids) * test_fraction))
    remaining, test = ids[n_test:], ids[:n_test]
    print(f'Student-disjoint split: seed={seed}, kfold={kfold}, '
          f'test_fraction={test_fraction}, test students={len(test)}, '
          f'train/validation pool={len(remaining)}', flush=True)
    if len(remaining) < kfold:
        raise ValueError(f"Not enough students for nonempty validation folds: "
                         f"{len(ids)} total, {len(test)} test, {len(remaining)} remaining, "
                         f"but kfold={kfold}. Add students or explicitly reduce kfold (>=2).")
    if response_schema is not None:
        if response_schema != "pitch_timing_v1":
            raise ValueError(f"Unknown response_schema: {response_schema}")
        def valid_response(response):
            return (isinstance(response, (list, tuple)) and len(response) == 2
                    and all(type(v) is int and v in (-100, 0, 1, 2, 3) for v in response))
    else:
        def valid_response(response):
            return response in (0, 1)
    for uid, events in students.items():
        if not events or any(len(attrs) != len(field_names) or not valid_response(response)
                             for attrs, _, response in events):
            raise ValueError(f"Invalid events for student {uid}")
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    (output / "student_sequences.json").write_text(json.dumps(students, ensure_ascii=False))
    print(f'Saved sequences: {(output / "student_sequences.json").resolve()}', flush=True)
    folds = [remaining[i::kfold] for i in range(kfold)]
    for fold in range(kfold):
        valid = folds[fold]
        train = [uid for uid in remaining if uid not in set(valid)]
        encoding = fit_encoding(students, train, field_names,
                                field_groups=field_groups,
                                base_question_indices=base_question_indices)
        artifact = {"format_version": 1, "fold": fold, "seed": seed,
                    "encoding": encoding,
                    "splits": {"train": train, "valid": valid, "test": test}}
        if response_schema is not None:
            artifact.update(format_version=2, response_schema=response_schema)
        (output / f"student_fold_{fold}.json").write_text(json.dumps(artifact, ensure_ascii=False))
        split_counts = ', '.join(
            f'{key}={len(group)} students/{sum(len(students[uid]) for uid in group)} events'
            for key, group in artifact['splits'].items())
        print(f'Fold {fold}: {split_counts}', flush=True)
        print(f'Fold {fold} training vocab: field sizes (PAD/UNK/MISSING included)='
              f'{[len(mapping) + 3 for mapping in encoding["fields"]]}, '
              f'question identities={len(encoding["questions"])}', flush=True)
        print(f'Saved fold: {(output / f"student_fold_{fold}.json").resolve()}', flush=True)
    return {"dataset_format": ("student_fields_multi_error_v1" if response_schema else "student_fields_v1"), "student_file": "student_sequences.json",
            "fold_file": "student_fold_{fold}.json", "folds": list(range(kfold)),
            "field_names": list(field_names), "split_seed": seed,
            "input_type": ["questions", "attributes"], "emb_path": ""}

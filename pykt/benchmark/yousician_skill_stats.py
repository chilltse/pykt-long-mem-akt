"""Reusable raw adapter and bounded-memory aggregation for Yousician skills."""
import csv
import hashlib
import json
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

from .ukulele_skill_tags import SKILLS, parse_event


def normalize_full(value):
    if type(value) is bool:
        return value
    if isinstance(value, str):
        return {"t": True, "f": False}.get(value.strip().lower())
    return None


def scope_key(record):
    e, part = record.get("exercise_id"), record.get("exercise_part_index")
    full = normalize_full(record.get("is_played_in_full"))
    if not isinstance(e, str) or not e or type(part) not in (int, float) or int(part) != part or full is None:
        return None
    return e, int(part), full


@dataclass(frozen=True)
class TaggedEvent:
    index: int
    prefix: bytes
    profile: object
    response: int
    reason: object


def tag_record(record, tagger):
    """Reuse the branch's canonical event-selection and fret decoder.
    Profiles depend only on score data. A filtered-out raw event breaks
    transition continuity; retained event labels still align with the baseline.
    """
    from pykt.preprocess.yousician_preprocess_kc_fmkc_standard import _events_to_event_rows
    raw = record["events_data"]
    data = json.loads(raw) if isinstance(raw, str) else raw
    inner = data.get("data", data)
    rows = _events_to_event_rows(data, include_event_index=True)
    retained = {row[0]: row for row in rows}
    digest = hashlib.sha256()
    previous = None
    last_index = -2
    for i, (pitch, strings, duration) in enumerate(zip(inner["pitches"], inner["strings"], inner["duration"])):
        token = json.dumps([pitch, strings, duration], separators=(",", ":"), ensure_ascii=True)
        digest.update(token.encode("ascii") + b"\n")
        if i not in retained:
            continue
        _, _, kc, response = retained[i]
        frets, played = kc.split("|")[2:4]
        # Follow the original context duration policy: positive integer only.
        current = parse_event(frets, played, duration if type(duration) is int and duration > 0 else None)
        profile = tagger.profile(current, previous, i == last_index + 1)
        reason = inner["reject_reason"][i]
        yield TaggedEvent(i, digest.digest(), profile, response, reason)
        previous, last_index = current, i


def pattern(profile):
    return (sum(v << i for i, v in enumerate(profile.q)),
            sum(v << i for i, v in enumerate(profile.known)))


class Counts:
    """Sparse count of skill-bit label and availability masks; no event arrays."""
    def __init__(self):
        self.patterns = Counter()
        self.reasons = Counter()
        self.barre = Counter()
        self.difficulty = [[0, 0.0, 0.0, 0, 0.0] for _ in SKILLS]

    def add(self, p, reason=None, response=None):
        key = pattern(p)
        self.patterns[key] += 1
        self.barre[(p.barre_status, p.barre_source)] += 1
        for i, (d, known, q) in enumerate(zip(p.difficulty, p.known, p.q)):
            if d is not None and known:
                r = self.difficulty[i]
                r[0] += 1
                r[1] += d
                r[2] += d*d
                if q:
                    r[3] += 1
                    r[4] += d*d
        if response is not None:
            self.reasons[(key, str(reason), int(response))] += 1

    def merge(self, other):
        self.patterns.update(other.patterns)
        self.reasons.update(other.reasons)
        self.barre.update(other.barre)
        for r, v in zip(self.difficulty, other.difficulty):
            for i in range(len(r)):
                r[i] += v[i]

    def rows(self):
        total = sum(self.patterns.values())
        for i, name in enumerate(SKILLS):
            bit = 1 << i
            known = sum(n for (_, m), n in self.patterns.items() if m & bit)
            pos = sum(n for (q, m), n in self.patterns.items() if q & m & bit)
            correct = sum(n for ((q, m), _, y), n in self.reasons.items() if q & m & bit and y == 1)
            observed = sum(n for ((q, m), _, _), n in self.reasons.items() if q & m & bit)
            dn, ds, dsq, pn, psq = self.difficulty[i]
            yield dict(skill=name, events=total, known=known, unknown=total-known, positive=pos,
                       coverage=pos/total if total else None,
                       positive_given_known=pos/known if known else None,
                       interactions_with_response=observed,
                       correct=correct if observed else None,
                       accuracy=correct/observed if observed else None,
                       difficulty_mean=ds/dn if dn else None,
                       difficulty_rms=(dsq/dn)**0.5 if dn else None,
                       positive_difficulty_rms=(psq/pn)**0.5 if pn else None)

    def pairs(self):
        for i, a in enumerate(SKILLS):
            for j, b in enumerate(SKILLS):
                mask = (1 << i) | (1 << j)
                known = a_pos = b_pos = both = 0
                for (q, m), n in self.patterns.items():
                    if m & mask != mask:
                        continue
                    known += n
                    a_pos += n * bool(q & (1 << i))
                    b_pos += n * bool(q & (1 << j))
                    both += n * (q & mask == mask)
                union = a_pos+b_pos-both
                denom = (a_pos*(known-a_pos)*b_pos*(known-b_pos))**0.5
                yield dict(skill_a=a, skill_b=b, jointly_known=known, both_positive=both,
                           a_positive=a_pos, b_positive=b_pos,
                           jaccard=both/union if union else None,
                           phi=(known*both-a_pos*b_pos)/denom if denom else None)

    def error_rows(self):
        for i, name in enumerate(SKILLS):
            bit = 1 << i
            c = Counter()
            for ((q, m), reason, y), n in self.reasons.items():
                if q & m & bit:
                    c[reason, y] += n
            total = sum(c.values())
            for (reason, y), n in sorted(c.items()):
                yield dict(skill=name, reject_reason=reason, response=y, events=n,
                           fraction=n/total if total else None)


class Catalog:
    """A unique observed score-prefix position per (exercise, part, full).
    Repeated attempts and exact truncated prefixes do not inflate catalogue.
    Divergent prefixes remain distinct; full and part are NEVER merged.
    """
    def __init__(self):
        self.seen = defaultdict(set)
        self.scopes = defaultdict(Counts)
        self.interactions = Counts()
        self.exercise_interactions = defaultdict(Counts)
        self.audit = Counter()
        self.users = set()
        self.scope_attempts = Counter()

    def add_attempt(self, record, events, position_sink=None):
        self.audit["play_records"] += 1
        if not events:
            self.audit["empty_records"] += 1
            return
        self.users.add(str(record.get("user_id")))
        key = scope_key(record)
        if key is None:
            self.audit["unknown_scope_records"] += 1
        else:
            self.scope_attempts[key] += 1
        for event in events:
            self.interactions.add(event.profile, event.reason, event.response)
            self.audit["retained_interactions"] += 1
            if key is None:
                self.audit["unknown_scope_interactions"] += 1
                continue
            self.exercise_interactions[(key[0], "full" if key[2] else "part")].add(event.profile, event.reason, event.response)
            position = (event.index, event.prefix)
            if position in self.seen[key]:
                continue
            self.seen[key].add(position)
            self.scopes[key].add(event.profile)
            self.audit["unique_scope_positions"] += 1
            if position_sink is not None:
                position_sink(key, event)

    def aggregates(self):
        out = {"full": Counts(), "part": Counts()}
        exercise = defaultdict(Counts)
        for key, counts in self.scopes.items():
            mode = "full" if key[2] else "part"
            out[mode].merge(counts)
            exercise[(key[0], mode)].merge(counts)
        return out, exercise


def write_csv(path, rows, columns):
    with Path(path).open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def write_reports(out, catalog):
    modes, exercise = catalog.aggregates()
    overall = dict(modes, interactions=catalog.interactions)
    skill_cols = ["skill", "events", "known", "unknown", "positive", "coverage",
                  "positive_given_known", "interactions_with_response", "correct", "accuracy",
                  "difficulty_mean", "difficulty_rms", "positive_difficulty_rms"]
    write_csv(out/"skill_summary.csv", (dict(view=v, **r) for v,c in overall.items() for r in c.rows()), ["view"]+skill_cols)
    write_csv(out/"skill_cooccurrence.csv", (dict(view=v, **r) for v,c in overall.items() for r in c.pairs()),
              ["view", "skill_a", "skill_b", "jointly_known", "both_positive", "a_positive", "b_positive", "jaccard", "phi"])
    write_csv(out/"exercise_skill_stats.csv", (dict(exercise_id=e, view=v, **r) for (e,v),c in sorted(exercise.items()) for r in c.rows()),
              ["exercise_id", "view"]+skill_cols)
    write_csv(out/"exercise_interaction_skill_stats.csv", (dict(exercise_id=e, view=v, **r) for (e,v),c in sorted(catalog.exercise_interactions.items()) for r in c.rows()),
              ["exercise_id", "view"]+skill_cols)
    write_csv(out/"part_skill_stats.csv", (dict(exercise_id=k[0], part_index=k[1], full=k[2], attempts=catalog.scope_attempts[k], **r)
              for k,c in sorted(catalog.scopes.items()) for r in c.rows()),
              ["exercise_id", "part_index", "full", "attempts"]+skill_cols)
    write_csv(out/"skill_error_reasons.csv", catalog.interactions.error_rows(),
              ["skill", "reject_reason", "response", "events", "fraction"])
    write_csv(out/"barre_audit.csv", (dict(view=v, status=s, source=x, events=n) for v,c in overall.items() for (s,x),n in sorted(c.barre.items())),
              ["view", "status", "source", "events"])

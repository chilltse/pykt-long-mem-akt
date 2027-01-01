"""Pure, deterministic nine-skill score profiler (Python >=3.7, no ML dependencies).

String order is Yousician's 0..3 (A,E,C,G), not chord-chart G,C,E,A.
q=0 with known=0 means UNKNOWN, not a negative label. No responses used.
"""
import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

SKILLS = ("single_note", "chord", "barre", "finger_stretch", "high_position",
          "position_shift", "chord_transition", "string_crossing",
          "short_duration")
VERSION = "ukulele_skill_v3"


@dataclass(frozen=True)
class SkillConfig:
    stretch_min: int = 3
    high_position_min: int = 5
    shift_min: int = 1
    chord_effort_min: float = 1.0
    finger_change_cost: float = 1.0
    string_cross_min: int = 1
    short_duration_cs: int = 10
    shift_hand_span: int = 3  # four consecutive frets; a modeling assumption


@dataclass(frozen=True)
class Event:
    frets: tuple  # four elements, None means string not played
    duration_cs: object

    @property
    def played(self):
        return tuple(i for i, f in enumerate(self.frets) if f is not None)

    @property
    def pressed(self):
        return {i: f for i, f in enumerate(self.frets) if f is not None and f > 0}

    @property
    def anchor(self):
        return min(self.pressed.values(), default=None)


@dataclass(frozen=True)
class Profile:
    q: tuple
    known: tuple
    difficulty: tuple  # raw units; None means unavailable
    barre_status: str
    barre_source: str


def parse_event(frets, strings, duration):
    """Canonical ^-delimited fields or lists. Never conflate absent with open."""
    def vals(v):
        if isinstance(v, (list, tuple)):
            return tuple(int(x) for x in v)
        return tuple(int(x) for x in str(v).split("^"))
    f, s = vals(frets), vals(strings)
    if len(f) != 4 or not s or len(s) != len(set(s)) or any(i not in range(4) for i in s):
        raise ValueError("Expected four frets and unique played strings 0..3")
    if any(f[i] < 0 for i in s):
        raise ValueError("Negative played fret")
    try:
        d = float(duration)
        d = d if 0 < d < float("inf") else None
    except (ValueError, TypeError):
        d = None
    return Event(tuple(f[i] if i in s else None for i in range(4)), d)


def feasible_hand_interval(event, hand_span=3):
    """Allowed anchor interval for a contiguous hand_span+1-fret window.

    All-open events have no observable fretting anchor. Shapes wider than
    the assumed window have no feasible interval in this model. Both give
    None, not a fabricated movement or a confirmed negative.
    """
    if hand_span < 0:
        raise ValueError("hand_span must be nonnegative")
    frets = event.pressed.values()
    if not frets:
        return None
    low, high = max(1, max(frets) - hand_span), min(frets)
    return (low, high) if low <= high else None


def minimum_position_shift(previous, current, hand_span=3):
    """Minimum necessary pairwise anchor displacement, not actual motion."""
    old = feasible_hand_interval(previous, hand_span)
    new = feasible_hand_interval(current, hand_span)
    if old is None or new is None:
        return None
    return max(0, new[0] - old[1], old[0] - new[1])


def load_chord_db(path):
    """Read optional chords-db lib/ukulele.json; resolve relative frets and reverse GCEA.
    Only complete entries with explicit barres AND fingers are trusted as weak evidence.
    Conflicting fingerings retain both alternatives. No online dependency.
    """
    data = json.loads(Path(path).read_text())
    if data.get("main", {}).get("strings") != 4 or data.get("tunings", {}).get("standard") != ["G4", "C4", "E4", "A4"]:
        raise ValueError("Expected chords-db standard GCEA ukulele JSON")
    out = {}
    for entries in data["chords"].values():
        for chord in entries:
            for pos in chord["positions"]:
                f, fingers, bars = pos.get("frets"), pos.get("fingers"), pos.get("barres")
                if not isinstance(f, list) or len(f) != 4 or not isinstance(fingers, list) or len(fingers) != 4 or not isinstance(bars, list):
                    continue
                base = int(pos.get("baseFret", 1))
                absolute = tuple(None if x < 0 else x + base - 1 if x > 0 else 0 for x in f)
                key = absolute[::-1]
                # A database bar should also correspond to a repeated nonzero finger
                # at the same relative fret (ignore diagram-only ambiguous annotations).
                same_finger = any(f[i] > 0 and f[i] == f[j] and fingers[i] == fingers[j] and fingers[i] > 0
                                  for i in range(4) for j in range(i+1, 4))
                if bool(bars) != same_finger:
                    continue
                out.setdefault(key, set()).add(bool(bars))
    return {k: frozenset(v) for k, v in out.items()}


def barre_geometry(event):
    """Span of feasible lowest-fret barre candidates; absent interior is unknown.
    Endpoints must be played at same positive fret, no interior open/low note.
    """
    p = event.pressed
    if not p:
        return 0, 0, False
    b = min(p.values())
    hits = [i for i in p if p[i] == b]
    width = endpoints = 0
    adjacent = False
    for a in hits:
        for z in hits:
            if z <= a:
                continue
            segment = event.frets[a:z+1]
            if any(f is not None and f < b for f in segment):
                continue
            width = max(width, z-a+1)
            endpoints = max(endpoints, sum(f == b for f in segment))
            adjacent = adjacent or any(x == b and y == b for x, y in zip(segment, segment[1:]))
    return width, endpoints, adjacent


def barre_label(event, lookup=None):
    width, count, adjacent = barre_geometry(event)
    evidence = (lookup or {}).get(event.frets)
    if evidence == frozenset((True, False)):
        return "optional", "database_conflict", width
    if evidence == frozenset((True,)) and width >= 2:
        return "likely", "database", width
    if evidence == frozenset((False,)):
        return ("optional" if width >= 2 else "unlikely"), "database_nonbarre", width
    if width < 2:
        return "unlikely", "rule", width
    if len(event.pressed) == 4 and adjacent:
        return "likely", "rule", width
    return "optional", "rule", width


class SkillTagger:
    def __init__(self, config=None, chord_db=None, cache_size=100000):
        self.config = config or SkillConfig()
        self.chord_db = chord_db or {}
        self.profile = lru_cache(maxsize=cache_size)(self._profile)

    def _profile(self, current, previous=None, adjacent=True):
        c = self.config
        p = current.pressed
        n = len(current.played)
        span = max(p.values()) - min(p.values()) if p else 0
        anchor = current.anchor
        status, source, width = barre_label(current, self.chord_db)
        shift = shape = cross = None
        if previous is not None and adjacent:
            old = previous.pressed
            old_anchor = previous.anchor
            shift = minimum_position_shift(previous, current, c.shift_hand_span)
            # Shape change independent of global fret shift. Open vs absent
            # do not invent a placement. Enter/leave pressed strings cost 1.
            if len(previous.played) >= 2 or n >= 2:
                shared = p.keys() & old.keys()
                shape = sum(abs((p[i]-anchor)-(old[i]-old_anchor)) for i in shared)
                shape += c.finger_change_cost * len(p.keys() ^ old.keys())
            else:
                shape = 0.0
            if n == 1 and len(previous.played) == 1:
                cross = abs(current.played[0]-previous.played[0])
        d = (float(n == 1), float(n), float(width) if width else 0.0,
             float(span), anchor, shift, shape, cross,
             100.0/current.duration_cs if current.duration_cs is not None else None)
        q = (n == 1, n >= 2, status == "likely", span >= c.stretch_min,
             anchor is not None and anchor >= c.high_position_min,
             shift is not None and shift >= c.shift_min,
             shape is not None and shape >= c.chord_effort_min,
             cross is not None and cross >= c.string_cross_min,
             current.duration_cs is not None and current.duration_cs == c.short_duration_cs)
        known = (True, True, status != "optional", True, anchor is not None,
                 shift is not None, shape is not None, cross is not None,
                 current.duration_cs is not None)
        return Profile(tuple(map(int, q)), tuple(map(int, known)), d, status, source)

    def from_context(self, attrs):
        """Drop-in for existing nine-field [pre,cur,next]. Raw gaps are not
        recoverable from prepared context; use raw adapter for strict gaps.
        """
        if len(attrs) != 9:
            raise ValueError("Expected canonical nine context fields")
        cur = parse_event(*attrs[3:6])
        prev = None if attrs[0] == "inf" else parse_event(*attrs[:3])
        return self.profile(cur, prev)

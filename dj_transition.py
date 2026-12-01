"""Local, metadata-driven transition planning for the two-deck DJ player."""

from __future__ import annotations

import math


MAX_BEATMATCH_ADJUSTMENT = 0.16


def _number(value, fallback=0.0):
    try:
        result = float(value)
    except (TypeError, ValueError):
        return fallback
    return result if math.isfinite(result) else fallback


def camelot_distance(first, second):
    """Return a normalized 0..1 distance between two Camelot wheel keys."""
    try:
        first_number, first_mode = int(first[:-1]), first[-1].upper()
        second_number, second_mode = int(second[:-1]), second[-1].upper()
        if (first_mode not in ("A", "B") or second_mode not in ("A", "B")
                or not 1 <= first_number <= 12 or not 1 <= second_number <= 12):
            return 0.5
    except (TypeError, ValueError, IndexError):
        return 0.5

    ring = min((first_number - second_number) % 12,
               (second_number - first_number) % 12)
    distance = float(ring) if first_mode == second_mode else (
        1.0 if ring == 0 else ring + 1.5)
    return min(1.0, distance / 6.0)


def best_tempo_match(incoming_bpm, target_bpm, max_adjustment=MAX_BEATMATCH_ADJUSTMENT):
    """Return the closest half/double-time playback ratio, or None if too far."""
    incoming_bpm = _number(incoming_bpm)
    target_bpm = _number(target_bpm)
    if incoming_bpm <= 0 or target_bpm <= 0:
        return None, 1.0

    factors = (
        target_bpm / incoming_bpm,
        (target_bpm * 2.0) / incoming_bpm,
        (target_bpm / 2.0) / incoming_bpm,
    )
    factor = min(factors, key=lambda value: abs(value - 1.0))
    adjustment = abs(factor - 1.0)
    if adjustment > max_adjustment:
        return None, adjustment
    return factor, adjustment


def transition_duration_profile(planned_sec, planned_beats, remaining_sec):
    """Bound a transition by the outgoing audio still available.

    The duration-bounding policy is adapted from PulseGrid's
    ``transition-policy.mjs``; see THIRD_PARTY_NOTICES.md.
    """
    safe_planned_sec = max(0.25, _number(planned_sec, 0.25))
    safe_planned_beats = max(0.0, _number(planned_beats))
    safe_remaining_sec = max(0.0, _number(remaining_sec, safe_planned_sec))
    effective_sec = max(0.25, min(safe_planned_sec, safe_remaining_sec))
    effective_beats = (
        safe_planned_beats * effective_sec / safe_planned_sec
        if safe_planned_beats > 0 else 0.0
    )
    return {
        "planned_sec": safe_planned_sec,
        "planned_beats": safe_planned_beats,
        "remaining_sec": safe_remaining_sec,
        "effective_sec": effective_sec,
        "effective_beats": effective_beats,
        "shortened": effective_sec + 0.05 < safe_planned_sec,
    }


def choose_transition_candidate(candidates, preferred_audio_path=None):
    """Prefer an explicitly selected track; otherwise rank by score and order."""
    candidates = list(candidates)
    if preferred_audio_path:
        return next(
            (candidate for candidate in candidates
             if candidate[2].get("audio_path") == preferred_audio_path),
            None,
        )
    return max(
        candidates,
        key=lambda candidate: (candidate[0], candidate[1]),
        default=None,
    )


def _stem(frame, name):
    levels = frame.get("stem_levels", {})
    if isinstance(levels, dict) and name in levels:
        return max(0.0, min(1.0, _number(levels[name])))
    return 0.5


def _metrics(payload, start, end):
    frames = payload.get("frames", [])
    if not isinstance(frames, list):
        return {"energy": 0.5, "vocals": 0.5, "drums": 0.5, "bass": 0.5}

    selected = [
        frame for frame in frames
        if isinstance(frame, dict)
        and start <= _number(frame.get("time"), -1.0) < end
    ]
    if not selected:
        selected = [
            frame for frame in frames
            if isinstance(frame, dict)
            and abs(_number(frame.get("time"), -1.0) - start) <= 0.5
        ]
    if not selected:
        return {"energy": 0.5, "vocals": 0.5, "drums": 0.5, "bass": 0.5}

    count = float(len(selected))
    return {
        "energy": sum(max(0.0, min(1.0, _number(frame.get("energy"), 0.5)))
                      for frame in selected) / count,
        "vocals": sum(_stem(frame, "vocals") for frame in selected) / count,
        "drums": sum(_stem(frame, "drums") for frame in selected) / count,
        "bass": sum(_stem(frame, "bass") for frame in selected) / count,
    }


def next_phrase_boundary(payload, position, bpm):
    """Find the next analyzed 8-bar downbeat, with beat-grid fallbacks."""
    frames = payload.get("frames", [])
    phrase_points = []
    beat_points = []
    if isinstance(frames, list):
        for frame in frames:
            if not isinstance(frame, dict) or not frame.get("downbeat"):
                continue
            moment = _number(frame.get("time"), -1.0)
            if moment <= position + 0.05:
                continue
            beat_points.append(moment)
            bar = int(_number(frame.get("bar"), -1))
            if bar >= 0 and bar % 8 == 0:
                phrase_points.append(moment)
    if phrase_points:
        return phrase_points[0]
    if beat_points:
        return beat_points[0]

    beat = 60.0 / max(1.0, _number(bpm, 120.0))
    bar = 4.0 * beat
    phrase = 8.0 * bar
    return (math.floor(position / phrase) + 1) * phrase


def _incoming_entry(payload, source_metrics, bpm):
    frames = payload.get("frames", [])
    if not isinstance(frames, list):
        return 0.0, {"energy": 0.5, "vocals": 0.5, "drums": 0.5, "bass": 0.5}, 0.0

    duration = max(0.0, _number(payload.get("duration")))
    max_intro = min(90.0, duration * 0.4) if duration else 90.0
    points = []
    fallback = []
    for frame in frames:
        if not isinstance(frame, dict) or not frame.get("downbeat"):
            continue
        moment = _number(frame.get("time"), -1.0)
        if moment < 0 or moment > max_intro:
            continue
        fallback.append(moment)
        bar = int(_number(frame.get("bar"), -1))
        if bar >= 0 and bar % 8 == 0:
            points.append(moment)
    if not points:
        points = fallback
    if not points:
        points = [0.0]

    beat = 60.0 / max(1.0, _number(bpm, 120.0))
    window = 16.0 * beat
    sections = payload.get("sections", [])
    best = None
    for moment in points:
        metrics = _metrics(payload, moment, moment + window)
        intro_bonus = 0.0
        if isinstance(sections, list) and any(
            isinstance(section, dict)
            and str(section.get("label", "")).lower() == "intro"
            and _number(section.get("start")) <= moment < _number(section.get("end"))
            for section in sections
        ):
            intro_bonus = 0.12
        energy_match = 1.0 - abs(metrics["energy"] - source_metrics["energy"])
        score = (
            0.34 * (1.0 - metrics["vocals"])
            + 0.25 * max(0.0, energy_match)
            + 0.19 * metrics["drums"]
            + 0.10 * (1.0 - metrics["bass"])
            + intro_bonus
        )
        if best is None or score > best[0]:
            best = (score, moment, metrics)
    return best[1], best[2], best[0]


def plan_candidate(source_payload, candidate_payload, source_position,
                   source_bpm, source_key):
    """Score one candidate and return the selected cue points and transition type."""
    candidate_bpm = _number(candidate_payload.get("estimated_bpm"))
    factor, tempo_adjustment = best_tempo_match(candidate_bpm, source_bpm)
    if candidate_bpm <= 0 or factor is None:
        return None

    source_out = next_phrase_boundary(source_payload, source_position, source_bpm)
    beat = 60.0 / max(1.0, _number(source_bpm, 120.0))
    source_metrics = _metrics(
        source_payload, max(source_position, source_out - 16.0 * beat), source_out)
    entry, incoming_metrics, entry_score = _incoming_entry(
        candidate_payload, source_metrics, candidate_bpm)

    candidate_key = candidate_payload.get("camelot_key", "")
    key_distance = camelot_distance(source_key, candidate_key)
    tempo_score = max(0.0, 1.0 - tempo_adjustment / MAX_BEATMATCH_ADJUSTMENT)
    harmonic_score = 1.0 - key_distance
    energy_score = 1.0 - abs(source_metrics["energy"] - incoming_metrics["energy"])
    vocal_score = 1.0 - source_metrics["vocals"] * incoming_metrics["vocals"]
    rhythm_score = 1.0 - abs(source_metrics["drums"] - incoming_metrics["drums"])
    bass_score = 1.0 - min(source_metrics["bass"], incoming_metrics["bass"])
    total = (
        0.25 * tempo_score
        + 0.24 * harmonic_score
        + 0.17 * max(0.0, energy_score)
        + 0.14 * vocal_score
        + 0.10 * max(0.0, rhythm_score)
        + 0.05 * bass_score
        + 0.05 * entry_score
    )

    vocal_overlap = source_metrics["vocals"] * incoming_metrics["vocals"]
    if tempo_adjustment > 0.08 or vocal_overlap > 0.30:
        style, duration_beats = "echo_out", 16
    elif key_distance > 0.34:
        style, duration_beats = "filter_blend", 32
    else:
        style, duration_beats = "bass_swap", 64

    return {
        "score": total,
        "factor": factor,
        "tempo_adjustment": tempo_adjustment,
        "key_distance": key_distance,
        "source_out": source_out,
        "incoming_entry": entry,
        "style": style,
        "duration_beats": duration_beats,
        "source_metrics": source_metrics,
        "incoming_metrics": incoming_metrics,
        "reason": (
            f"{style.replace('_', ' ')} · "
            f"{tempo_adjustment * 100:.1f}% tempo adjustment · "
            f"key distance {key_distance:.2f}"
        ),
    }

import unittest

from dj_transition import (
    best_tempo_match,
    camelot_distance,
    choose_transition_candidate,
    next_phrase_boundary,
    plan_candidate,
    transition_duration_profile,
)


class TransitionPlanningTests(unittest.TestCase):
    def test_tempo_matching_considers_half_time_and_rejects_large_adjustments(self):
        factor, adjustment = best_tempo_match(64, 128)
        self.assertAlmostEqual(factor, 1.0)
        self.assertAlmostEqual(adjustment, 0.0)

        factor, _ = best_tempo_match(90, 128)
        self.assertIsNone(factor)

    def test_camelot_distance_handles_adjacent_and_unknown_keys(self):
        self.assertAlmostEqual(camelot_distance("8A", "9A"), 1.0 / 6.0)
        self.assertEqual(camelot_distance("8A", "8B"), 1.0 / 6.0)
        self.assertEqual(camelot_distance("", "8B"), 0.5)

    def test_phrase_boundary_uses_eighth_bar_and_future_only(self):
        payload = {"frames": [
            {"time": 8.0, "downbeat": True, "bar": 4},
            {"time": 16.0, "downbeat": True, "bar": 8},
            {"time": 32.0, "downbeat": True, "bar": 16},
        ]}
        self.assertEqual(next_phrase_boundary(payload, 9.0, 120), 16.0)

    def test_candidate_prefers_harmonic_beatmatched_track(self):
        source = {
            "frames": [
                {"time": 8.0, "downbeat": True, "bar": 8,
                 "energy": 0.7, "stem_levels": {
                     "vocals": 0.1, "drums": 0.8, "bass": 0.6}},
            ],
        }
        candidate = {
            "estimated_bpm": 120,
            "camelot_key": "8A",
            "duration": 180,
            "sections": [{"start": 0, "end": 30, "label": "Intro"}],
            "frames": [
                {"time": 0.0, "downbeat": True, "bar": 0, "energy": 0.7,
                 "stem_levels": {"vocals": 0.0, "drums": 0.8, "bass": 0.1}},
            ],
        }
        result = plan_candidate(source, candidate, 1.0, 120, "8A")
        self.assertEqual(result["style"], "bass_swap")
        self.assertEqual(result["incoming_entry"], 0.0)
        self.assertGreater(result["score"], 0.8)

    def test_candidate_outside_beatmatch_range_is_rejected(self):
        source = {"estimated_bpm": 120, "camelot_key": "8A", "frames": []}
        candidate = {"estimated_bpm": 150, "camelot_key": "8A", "frames": []}
        self.assertIsNone(plan_candidate(source, candidate, 0.0, 120, "8A"))

    def test_duration_profile_shortens_to_remaining_audio(self):
        profile = transition_duration_profile(30, 64, 15)
        self.assertEqual(profile["effective_sec"], 15)
        self.assertEqual(profile["effective_beats"], 32)
        self.assertTrue(profile["shortened"])

    def test_explicitly_selected_candidate_overrides_automatic_ranking(self):
        highest = (0.95, 0, {"audio_path": "best-match.wav"})
        selected = (0.70, -1, {"audio_path": "selected.wav"})
        self.assertIs(
            choose_transition_candidate([highest, selected], "selected.wav"),
            selected,
        )
        self.assertIsNone(
            choose_transition_candidate([highest], "missing.wav"))
        self.assertIs(
            choose_transition_candidate([selected, highest]),
            highest,
        )


if __name__ == "__main__":
    unittest.main()

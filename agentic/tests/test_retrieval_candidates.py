"""Checks that VLM rerank keeps its reduced candidate budget source-balanced."""

import unittest

from types import SimpleNamespace
from unittest.mock import patch

from agentic_retrieval import RERANK_CANDIDATE_LIMIT, _balanced_unique_candidates, compose_frame_budget, vlm_rerank


class BalancedRerankCandidateTests(unittest.TestCase):
    def test_round_robin_halves_candidate_budget_without_dropping_sources(self):
        sources = [list(range(start, start + 12)) for start in (0, 20, 40, 60, 80)]

        selected = _balanced_unique_candidates(sources, RERANK_CANDIDATE_LIMIT)

        self.assertEqual(len(selected), 21)
        counts = [sum(candidate in source for candidate in selected) for source in sources]
        self.assertEqual(counts, [5, 4, 4, 4, 4])

    def test_duplicate_frames_do_not_waste_the_candidate_budget(self):
        sources = [[1, 2, 3, 4], [1, 5, 6], [2, 7], [8], [9]]

        selected = _balanced_unique_candidates(sources, RERANK_CANDIDATE_LIMIT)

        self.assertEqual(selected, [1, 5, 2, 8, 9, 3, 6, 7, 4])


class ActualEvidenceTests(unittest.TestCase):
    def test_rerank_requires_exact_submitted_ids(self):
        thumbnails = [{"frame_idx": idx, "timestamp": idx / 30, "base64": "frame"} for idx in [14, 42, 79]]
        raw = '{"selected_frame_indices":[1, 2, 5, -1, 99, 42, 42, 79.5, true, 14, 79]}'
        completion = SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=raw))])
        with patch("agentic_retrieval.vlm_chat_completion", return_value=completion):
            hits, info = vlm_rerank(object(), "test", "question", "category", {}, thumbnails)
        self.assertEqual(hits, [42, 14, 79])
        self.assertEqual(info["candidate_indices"], [14, 42, 79])

    def test_sources_cover_each_selected_frame_once(self):
        selected, sources = compose_frame_budget(
            {"anchors": [0, 200], "scene_change": [0, 42, 93, 159]},
            [0, 42, 136], [93, 136], {}, 201, 16,
        )
        self.assertEqual(len(selected), 16)
        self.assertEqual(set(sources), set(selected))
        self.assertEqual(sources[0], "anchors")


if __name__ == "__main__":
    unittest.main()

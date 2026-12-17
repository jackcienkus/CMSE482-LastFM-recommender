"""Check production call routing separately from genuine Hadoop integration runs."""
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

import hadoop_similarity
import recommender
import reproduce


CATALOG = {
    "s1": {"artist": "A", "title": "One", "tags": ["rock"]},
    "s2": {"artist": "B", "title": "Two", "tags": ["pop"]},
    "s3": {"artist": "C", "title": "Three", "tags": ["rock", "pop"]},
}
COUNTS = np.array([[4, 2, 0], [2, 3, 1]], dtype=np.int32)


def numerical_cross(queries, references, **kwargs):
    return reproduce.cosine_similarity(np.vstack((queries, references)))[:len(queries), len(queries):]


class HadoopIntegrationTests(unittest.TestCase):
    def test_default_analysis_routes_user_item_and_tag_cosines_to_hadoop(self):
        test = np.array([[False, True, False], [True, False, False]])
        train = COUNTS.copy()
        train[test] = 0
        with patch.object(reproduce, "read_catalog", return_value=(CATALOG, {})), \
                patch.object(reproduce, "make_split", return_value=(COUNTS, train, test, {})), \
                patch.object(hadoop_similarity, "compute_similarity",
                             side_effect=lambda rows, **kwargs: reproduce.cosine_similarity(rows)) as backend:
            result = reproduce.analyze(Path("unused-data"))
        self.assertEqual(len(result["models"]), 4)
        self.assertEqual(backend.call_count, 3)
        np.testing.assert_array_equal(backend.call_args_list[0].args[0], np.log1p(train).T)
        np.testing.assert_array_equal(backend.call_args_list[2].args[0], np.log1p(train))

    def test_legacy_flag_cannot_silently_select_numpy(self):
        with self.assertRaisesRegex(ValueError, "requires Hadoop"):
            reproduce.analyze(Path("unused-data"), use_hadoop=False)

    def test_live_engine_uses_hadoop_and_reuses_only_unchanged_rating_snapshots(self):
        with patch.object(hadoop_similarity, "compute_similarity",
                          side_effect=reproduce.cosine_similarity) as pairwise, \
                patch.object(hadoop_similarity, "compute_cross_similarity",
                             side_effect=numerical_cross) as cross:
            engine = recommender.RecommenderEngine.from_cohort(
                CATALOG, sorted(CATALOG), ["listener1", "listener2"], COUNTS
            )
            self.assertEqual(pairwise.call_count, 2)
            ratings = [{"song_id": "s1", "rating": 4, "updated_at": "test"}]
            locals_ = {"Alice": {"s1": 4}, "Bob": {"s1": 3, "s3": 5}}
            for method in recommender.METHODS:
                profile = engine.profile("Alice", ratings, locals_, method=method)
                self.assertNotIn("s1", [row["song_id"] for row in profile["recommendations"]])
            self.assertEqual(cross.call_count, 1)
            self.assertEqual(cross.call_args.args[1].shape, (3, 3))
            locals_["Bob"]["s3"] = 2
            engine.profile("Alice", ratings, locals_)
            self.assertEqual(cross.call_count, 2)
            ratings[0]["rating"] = 2
            engine.profile("Alice", ratings, locals_)
            self.assertEqual(cross.call_count, 3)

    def test_backend_failure_cannot_fall_back_to_numpy(self):
        with patch.object(hadoop_similarity, "compute_similarity", side_effect=FileNotFoundError("Hadoop missing")):
            with self.assertRaisesRegex(FileNotFoundError, "Hadoop missing"):
                recommender.RecommenderEngine.from_cohort(
                    CATALOG, sorted(CATALOG), ["listener1", "listener2"], COUNTS
                )


if __name__ == "__main__":
    unittest.main()

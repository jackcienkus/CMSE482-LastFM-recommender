"""Tests for Hadoop MapReduce cosine similarity, user ratings storage, and recommender output."""
import io
from pathlib import Path
import tempfile
import unittest

import numpy as np

import auth
import hadoop_similarity
import recommender
import reproduce


def sample_cohort():
    catalog = {
        "S1": {"artist": "Artist A", "title": "Song One", "tags": ["rock", "pop"]},
        "S2": {"artist": "Artist B", "title": "Song Two", "tags": ["rock", "indie"]},
        "S3": {"artist": "Artist C", "title": "Song Three", "tags": ["pop", "dance"]},
        "S4": {"artist": "Artist D", "title": "Song Four", "tags": ["jazz"]},
    }
    songs = ["S1", "S2", "S3", "S4"]
    users = ["u1_listener_id", "u2_listener_id", "u3_listener_id"]
    counts = np.array([
        [5, 4, 0, 0],
        [4, 5, 3, 0],
        [0, 0, 2, 5],
    ], dtype=np.int32)
    return catalog, songs, users, counts


class HadoopSimilarityTests(unittest.TestCase):
    def test_mapreduce_matches_cosine_similarity_with_zero_rows(self):
        matrix = np.array([
            [3.0, 0.0, 1.5, 0.0],
            [0.0, 0.0, 0.0, 0.0],
            [1.0, 2.0, 0.5, 0.0],
            [0.0, 4.0, 0.0, 2.0],
        ])
        expected = reproduce.cosine_similarity(matrix)
        actual = hadoop_similarity.local_mapreduce_similarity(matrix)
        np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=1e-12)

    def test_individual_streaming_stages_over_stdio(self):
        triples = "0\t0\t3.0\n0\t1\t4.0\n1\t0\t3.0\n1\t1\t4.0\n"
        norm_out = io.StringIO()
        hadoop_similarity.STAGES["norm-reduce"](io.StringIO(triples), norm_out)
        sorted_cooccur = hadoop_similarity._shuffle_and_sort(norm_out.getvalue())
        cooccur_out = io.StringIO()
        hadoop_similarity.STAGES["cooccur-reduce"](io.StringIO(sorted_cooccur), cooccur_out)
        sorted_sum = hadoop_similarity._shuffle_and_sort(cooccur_out.getvalue())
        sum_out = io.StringIO()
        hadoop_similarity.STAGES["sum-reduce"](io.StringIO(sorted_sum), sum_out)
        row_a, row_b, score = sum_out.getvalue().strip().split("\t")
        self.assertEqual((row_a, row_b), ("0", "1"))
        self.assertAlmostEqual(float(score), 1.0, places=12)


class RecommenderAndRatingsTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.store = auth.AuthStore(Path(self.directory.name) / "users.sqlite3")
        self.store.register("Alice", "a sufficiently long test password")
        self.store.register("Bob", "a sufficiently long test password")
        self.engine = recommender.RecommenderEngine.from_cohort(
            *sample_cohort(), similarity_fn=reproduce.cosine_similarity
        )

    def test_ratings_crud_and_validation(self):
        self.store.set_rating("Alice", "S1", 5)
        self.store.set_rating("Alice", "S1", 4)
        self.store.set_rating("Alice", "S2", 3)
        ratings = self.store.get_ratings("alice")
        self.assertEqual({r["song_id"]: r["rating"] for r in ratings}, {"S1": 4, "S2": 3})

        for bad_song, bad_rating in [("", 5), ("S1", 0), ("S1", 6), ("S1", True), ("S1", "5")]:
            with self.assertRaises(auth.AuthError):
                self.store.set_rating("Alice", bad_song, bad_rating)

        self.store.delete_rating("Alice", "S2")
        self.assertEqual([r["song_id"] for r in self.store.get_ratings("Alice")], ["S1"])

        self.store.replace_ratings("Alice", [("S3", 5), ("S4", 2)])
        self.assertEqual({r["song_id"]: r["rating"] for r in self.store.get_ratings("Alice")}, {"S3": 5, "S4": 2})

    def test_recommendations_exclude_rated_and_find_similar_users(self):
        self.store.set_rating("Alice", "S1", 5)
        self.store.set_rating("Bob", "S1", 5)
        self.store.set_rating("Bob", "S2", 4)

        for method in recommender.METHODS:
            profile = self.engine.profile(
                "Alice",
                self.store.get_ratings("Alice"),
                self.store.all_user_ratings(),
                method=method,
            )
            rated_ids = {item["song_id"] for item in profile["ratings"]}
            rec_ids = [item["song_id"] for item in profile["recommendations"]]
            self.assertEqual(rated_ids, {"S1"})
            self.assertTrue(rec_ids)
            self.assertNotIn("S1", rec_ids)
            self.assertIn("S2", rec_ids)

            similar_names = [u["display_name"] for u in profile["similar_users"]]
            self.assertIn("Bob", similar_names)
            self.assertNotIn("Alice", similar_names)
            self.assertTrue(any(u["source"] == "Taste Profile cohort" for u in profile["similar_users"]))


if __name__ == "__main__":
    unittest.main()

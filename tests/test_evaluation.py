import unittest

from ml.evaluate import hit_rate_at_k, split_by_user


class EvaluationTests(unittest.TestCase):
    def test_latest_positive_and_all_same_timestamp_rows_are_held_out(self):
        ratings = [
            {"userId": 1, "movieId": 1, "rating": 3.5, "timestamp": 1},
            {"userId": 1, "movieId": 2, "rating": 4, "timestamp": 2},
            {"userId": 1, "movieId": 3, "rating": 5, "timestamp": 3},
            {"userId": 1, "movieId": 4, "rating": 4, "timestamp": 4},
            {"userId": 1, "movieId": 5, "rating": 4, "timestamp": 50},
            {"userId": 1, "movieId": 6, "rating": 4, "timestamp": 50},
            {"userId": 1, "movieId": 7, "rating": 2, "timestamp": 50},
            {"userId": 2, "movieId": 10, "rating": 4, "timestamp": 1},
            {"userId": 2, "movieId": 11, "rating": 4, "timestamp": 2},
            {"userId": 2, "movieId": 12, "rating": 4, "timestamp": 3},
            {"userId": 2, "movieId": 13, "rating": 4, "timestamp": 4},
        ]
        training, cases, eligible = split_by_user(ratings)
        self.assertEqual(eligible, 1)
        self.assertEqual(len(cases), 1)
        self.assertEqual(cases[0]["target"], 6)
        self.assertEqual([row["movieId"] for row in cases[0]["choices"]], [4, 3, 2, 1])
        user_training = [row for row in training if row["userId"] == 1]
        self.assertFalse({5, 6, 7}.intersection(row["movieId"] for row in user_training))

    def test_hit_rate_at_k_small_example(self):
        recommendations = [[3, 2, 1], [9], []]
        self.assertAlmostEqual(hit_rate_at_k(recommendations, [2, 2, 7], k=2), 1 / 3)
        self.assertEqual(hit_rate_at_k([], [], k=10), 0.0)


if __name__ == "__main__":
    unittest.main()

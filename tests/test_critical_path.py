import os
import sqlite3
import tempfile
import unittest
from pathlib import Path

from fastapi.testclient import TestClient


TEMP_ROOT = tempfile.TemporaryDirectory(prefix="movie-night-tests-")
os.environ["STORAGE_DB"] = str(Path(TEMP_ROOT.name) / "initial.sqlite")
os.environ["MODEL_PATH"] = str(Path(TEMP_ROOT.name) / "initial-model.json")
os.environ["COLLECTOR_LOG"] = str(Path(TEMP_ROOT.name) / "collector.jsonl")

from collector.app import app as collector_app
from ml import app as ml_module
from storage import app as storage_module
from visualization.app import app as visualization_app


TOY_MOVIES = [
    {"movieId": 1, "title": "First (2000)", "genres": "Drama"},
    {"movieId": 2, "title": "Second (2001)", "genres": "Drama|Comedy"},
    {"movieId": 3, "title": "Third (2002)", "genres": "Comedy"},
]
TOY_RATINGS = [
    {"userId": 1, "movieId": 1, "rating": 5},
    {"userId": 1, "movieId": 2, "rating": 4},
    {"userId": 2, "movieId": 1, "rating": 4},
    {"userId": 2, "movieId": 2, "rating": 5},
]


class CollectorTests(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(collector_app)

    def test_batch_and_invalid_kind(self):
        result = self.client.get("/batch/movies", params={"offset": 0, "limit": 1})
        self.assertEqual(result.status_code, 200)
        self.assertEqual(result.json()["total"], 9742)
        self.assertEqual(len(result.json()["items"]), 1)
        self.assertEqual(self.client.get("/batch/unknown").status_code, 404)


class VisualizationTests(unittest.TestCase):
    def test_page_uses_configured_master_url(self):
        response = TestClient(visualization_app).get("/")
        self.assertEqual(response.status_code, 200)
        self.assertIn('const API = "http://localhost:8000";', response.text)
        self.assertNotIn("__MASTER_URL__", response.text)
        self.assertIn("История действий", response.text)


class StorageTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory(prefix="movie-night-storage-")
        self.addCleanup(folder.cleanup)
        storage_module.DB = str(Path(folder.name) / "movies.sqlite")
        with sqlite3.connect(storage_module.DB) as db:
            db.executescript("""
                CREATE TABLE movies (movie_id INTEGER PRIMARY KEY, title TEXT NOT NULL, genres TEXT NOT NULL);
                CREATE TABLE ratings (user_id INTEGER, movie_id INTEGER, rating REAL, PRIMARY KEY(user_id,movie_id));
                CREATE INDEX ratings_movie ON ratings(movie_id);
                CREATE TABLE scenario_history (id INTEGER PRIMARY KEY AUTOINCREMENT, created_at TEXT NOT NULL, action TEXT NOT NULL, details TEXT NOT NULL);
            """)
        self.client = TestClient(storage_module.app)

    def test_batch_import_is_idempotent_and_missing_film_is_404(self):
        movie_batch = {"items": TOY_MOVIES}
        self.assertEqual(self.client.post("/movies/batch", json=movie_batch).status_code, 200)
        self.assertEqual(self.client.post("/movies/batch", json=movie_batch).status_code, 200)
        ratings = {"items": [{"userId": row["userId"], "movieId": row["movieId"], "rating": row["rating"]} for row in TOY_RATINGS]}
        self.assertEqual(self.client.post("/ratings/batch", json=ratings).status_code, 200)
        self.client.post("/ratings/batch", json=ratings)
        self.assertEqual(self.client.get("/stats").json(), {"movies": 3, "ratings": 4})
        self.assertEqual(self.client.post("/ratings", json={"userId": 1, "movieId": 999, "rating": 4}).status_code, 404)
        self.assertEqual(self.client.post("/ratings", json={"userId": 1, "movieId": 1, "rating": 5.5}).status_code, 422)

    def test_scenario_history_is_saved_and_limited(self):
        first = self.client.post("/history", json={"action": "search", "details": {"query": "Matrix", "count": 2}})
        self.assertEqual(first.status_code, 200)
        self.assertEqual(self.client.post("/history", json={"action": "train", "details": {"movies": 3}}).status_code, 200)
        items = self.client.get("/history", params={"limit": 1}).json()["items"]
        self.assertEqual(len(items), 1)
        self.assertEqual(items[0]["action"], "train")
        self.assertEqual(self.client.get("/history", params={"limit": 2}).json()["items"][1]["details"]["query"], "Matrix")
        self.assertEqual(self.client.post("/history", json={"action": "unknown"}).status_code, 422)


class MLTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory(prefix="movie-night-model-")
        self.addCleanup(folder.cleanup)
        ml_module.ARTIFACT = Path(folder.name) / "model.json"
        self.client = TestClient(ml_module.app)

    def test_create_train_recommend_and_preserve_model_state(self):
        created = self.client.post("/models")
        self.assertEqual(created.status_code, 200)
        self.assertEqual(created.json()["status"], "created")
        self.assertEqual(self.client.get("/summary").json()["status"], "created")
        self.assertEqual(self.client.post("/models").json()["status"], "created")

        data = {"movies": TOY_MOVIES, "ratings": TOY_RATINGS}
        trained = self.client.post("/train", json=data)
        self.assertEqual(trained.status_code, 200)
        self.assertEqual(self.client.get("/summary").json()["status"], "trained")
        self.assertEqual(self.client.post("/models").json()["status"], "trained")

        response = self.client.post("/recommend", json={"choices": [{"movieId": 1, "rating": 5}], "limit": 10})
        self.assertEqual(response.status_code, 200)
        items = response.json()["items"]
        self.assertTrue(items)
        self.assertEqual(items[0]["movieId"], 2)
        self.assertNotIn(1, [item["movieId"] for item in items])
        self.assertTrue(all(item["movieId"] in {movie["movieId"] for movie in TOY_MOVIES} for item in items))

    def test_errors_before_training_and_for_invalid_requests(self):
        self.assertEqual(self.client.post("/recommend", json={"choices": [{"movieId": 1, "rating": 5}]}).status_code, 409)
        self.client.post("/models")
        self.assertEqual(self.client.post("/recommend", json={"choices": [{"movieId": 1, "rating": 5}]}).status_code, 409)
        self.assertEqual(self.client.post("/train", json={"movies": TOY_MOVIES, "ratings": TOY_RATINGS}).status_code, 200)
        self.assertEqual(self.client.post("/recommend", json={"choices": [{"movieId": 999, "rating": 5}]}).status_code, 404)
        self.assertEqual(self.client.post("/recommend", json={"choices": [{"movieId": 1, "rating": 5.5}]}).status_code, 422)
        self.assertEqual(self.client.post("/recommend", json={"choices": []}).status_code, 422)


if __name__ == "__main__":
    unittest.main()

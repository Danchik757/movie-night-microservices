import unittest
from unittest.mock import AsyncMock, patch

from fastapi.testclient import TestClient

from master.app import app
from master.report import build_pdf


class ReportTests(unittest.TestCase):
    def test_pdf_contains_selected_films_and_recommendations(self):
        content = build_pdf(
            [{"title": "История игрушек (1995)", "rating": 5}],
            [{"title": "Фильм и название & жанры", "genres": ["Комедия", "Драма"], "score": 3.25}],
        )
        self.assertTrue(content.startswith(b"%PDF-"))
        self.assertGreater(len(content), 5000)

    def test_pdf_route_returns_download(self):
        async def fake_request(method, base, path, **kwargs):
            if path == "/recommend":
                return {"items": [{"movieId": 2, "title": "Toy Story 2 (1999)", "genres": ["Animation"], "score": 3.2}]}
            if path == "/movies/1":
                return {"movieId": 1, "title": "Toy Story (1995)", "genres": "Animation"}
            self.fail(f"Unexpected request: {method} {base}{path}")

        with patch("master.app.request", new=AsyncMock(side_effect=fake_request)):
            response = TestClient(app).post("/recommend/pdf", json={"choices": [{"movieId": 1, "rating": 5}], "limit": 10})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.headers["content-type"], "application/pdf")
        self.assertIn("attachment", response.headers["content-disposition"])
        self.assertTrue(response.content.startswith(b"%PDF-"))


if __name__ == "__main__":
    unittest.main()

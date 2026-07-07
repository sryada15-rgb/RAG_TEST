import io
import unittest

from fastapi.testclient import TestClient

from app.main import app


class MainAppTests(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(app)

    def test_root_returns_message(self):
        response = self.client.get("/")
        self.assertEqual(response.status_code, 200)
        self.assertIn("Healthcare RAG", response.text)

    def test_query_returns_answer(self):
        response = self.client.post(
            "/query",
            json={"question": "What does Premium Care cover?"},
        )
        self.assertEqual(response.status_code, 200)
        self.assertIn("answer", response.json())
        self.assertIn("sources", response.json())

    def test_upload_returns_message(self):
        file_content = b"policy_name,coverage\nPremium Care,Covers telehealth\n"
        response = self.client.post(
            "/upload",
            files={"file": ("sample.csv", io.BytesIO(file_content), "text/csv")},
        )
        self.assertEqual(response.status_code, 200)
        self.assertIn("message", response.json())


if __name__ == "__main__":
    unittest.main()

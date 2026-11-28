import unittest
from fastapi.testclient import TestClient
from main import app

client = TestClient(app)

class TestFastAPIEndpoints(unittest.TestCase):

    def test_home(self):
        response = client.get("/")
        self.assertEqual(response.status_code, 200)
        self.assertIn("message", response.json())

    def test_text_analysis(self):
        response = client.post("/api/analyze/text", json={"text": "I am so happy and excited today!"})
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertIn("emotion", data)
        self.assertIn("confidence", data)
        self.assertIn("probabilities", data)
        self.assertEqual(data["emotion"], "happy")

    def test_multimodal_fusion_endpoint(self):
        text_res = {
            "emotion": "happy",
            "confidence": 0.92,
            "probabilities": {"happy": 0.92, "neutral": 0.08}
        }
        voice_res = {
            "emotion": "happy",
            "confidence": 0.85,
            "probabilities": {"happy": 0.85, "neutral": 0.15}
        }
        face_res = {
            "emotion": "happy",
            "confidence": 0.80,
            "face_detected": True,
            "probabilities": {"happy": 0.80, "neutral": 0.20}
        }

        response = client.post("/api/analyze/multimodal", json={
            "text_result": text_res,
            "face_result": face_res,
            "voice_result": voice_res
        })
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertEqual(data["final_emotion"], "happy")
        self.assertEqual(data["agreement"], "3/3")
        self.assertIn("fusion_score", data)
        self.assertNotIn("accuracy", data)

    def test_multimodal_missing_modalities(self):
        text_res = {
            "emotion": "angry",
            "confidence": 0.88,
            "probabilities": {"angry": 0.88, "neutral": 0.12}
        }
        face_res = {
            "emotion": "neutral",
            "confidence": 0.0,
            "face_detected": False,
            "probabilities": {"neutral": 1.0}
        }
        
        response = client.post("/api/analyze/multimodal", json={
            "text_result": text_res,
            "face_result": face_res,
            "voice_result": None
        })
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertEqual(data["final_emotion"], "angry")
        self.assertEqual(data["agreement"], "1/1")
        self.assertEqual(data["active_modalities_count"], 1)

    def test_dataset_stats(self):
        response = client.get("/api/dataset/stats")
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertIn("stats", data)
        self.assertIn("total_images", data)

if __name__ == "__main__":
    unittest.main()


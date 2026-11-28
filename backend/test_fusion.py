import unittest
from fusion import normalize_emotion_label, normalize_probabilities, fuse_modalities

class TestFusion(unittest.TestCase):
    
    def test_normalize_labels(self):
        self.assertEqual(normalize_emotion_label("admiration", "text"), "happy")
        self.assertEqual(normalize_emotion_label("calm", "voice"), "neutral")
        self.assertEqual(normalize_emotion_label("fearful", "voice"), "fear")
        self.assertEqual(normalize_emotion_label("surprised", "voice"), "surprise")
        self.assertEqual(normalize_emotion_label("angry", "face"), "angry")

    def test_fusion_all_agree(self):
        text_res = {"emotion": "joy", "confidence": 0.9, "probabilities": {"joy": 0.9, "sadness": 0.1}}
        face_res = {"emotion": "happy", "confidence": 0.85, "face_detected": True, "probabilities": {"happy": 0.85, "sad": 0.15}}
        voice_res = {"emotion": "happy", "confidence": 0.80, "probabilities": {"happy": 0.80, "sad": 0.20}}
        
        result = fuse_modalities(text_res, face_res, voice_res)
        self.assertEqual(result["final_emotion"], "happy")
        self.assertEqual(result["agreement"], "3/3")
        self.assertGreater(result["fusion_score"], 0.8)

    def test_fusion_missing_face(self):
        text_res = {"emotion": "joy", "confidence": 0.9, "probabilities": {"joy": 0.9, "sadness": 0.1}}
        face_res = {"emotion": "neutral", "confidence": 0.0, "face_detected": False}
        voice_res = {"emotion": "sad", "confidence": 0.70, "probabilities": {"sad": 0.70, "happy": 0.30}}
        
        result = fuse_modalities(text_res, face_res, voice_res)
        self.assertEqual(result["final_emotion"], "happy")
        self.assertEqual(result["agreement"], "1/2")

    def test_fusion_no_modalities(self):
        result = fuse_modalities(None, None, None)
        self.assertEqual(result["final_emotion"], "neutral")
        self.assertEqual(result["agreement"], "0/0")
        self.assertEqual(result["fusion_score"], 0.0)

if __name__ == "__main__":
    unittest.main()

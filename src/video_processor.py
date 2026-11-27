
from pathlib import Path
from collections import Counter, deque

import cv2
import joblib
import numpy as np

from src.vision.hand_detector import HandDetector
from src.vision.feature_extractor import FeatureExtractor


# Find the project root directory.
PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Locate the trained model (MLP classifier with ExtraTrees backup).
BACKUP_MODEL_PATH = PROJECT_ROOT / "models" / "static_sign_extratrees.joblib"
MODEL_PATH = PROJECT_ROOT / "models" / "static_sign_mlp.joblib"

# Load the trained classifier (fallback to ExtraTrees if needed).
if MODEL_PATH.exists():
    model = joblib.load(MODEL_PATH)
else:
    model = joblib.load(BACKUP_MODEL_PATH)


class SignVideoProcessor:
    def __init__(self):
        self.detector = HandDetector()
        self.extractor = FeatureExtractor()
        self.prediction_history = deque(maxlen=5)

    def process_frame(self, frame):

        # make copy of frame
        display_frame = frame.copy()
       
        # detect hands
        result= self.detector.detect(frame)
    
        # draw landmaks
       
        display_frame = self.detector.draw_landmarks(display_frame, result)

        
        if not result.hand_landmarks:
            self.prediction_history.clear()

            return {
                "frame": display_frame, "sign": "No hand detected", 
                "confidence": 0.0, "status":"Show hand to camera" 
            }
        
        # feature extraction
        features = self.extractor.extract(
            result.hand_landmarks, 
            result.handedness, )


        # predicting class and probability
        probabilites = model.predict_proba(features.reshape(1,-1))[0]

        raw_index= int(np.argmax(probabilites))
        
        # smooth prediction 
        self.prediction_history.append(raw_index)
        votes = Counter(self.prediction_history)
        stable_index, vote_count= votes.most_common(1)[0]
        confidence= float(probabilites[raw_index])


        # Convert the class index into sign.
        if stable_index <= 4:
            sign = chr(ord("A") + stable_index)
        else:
            sign = str(stable_index - 5)

        # Only display a sign when enough recent frames agree
        # and the current frame meets the confidence threshold.
        if vote_count >= 3 and confidence >= 0.40:
            status = "Sign recognized"
        else:
            sign = "Uncertain"
            status = "Hold the sign steadily"

        return {
            "frame": display_frame,
            "sign": sign,
            "confidence": confidence,
            "status": status,
        }

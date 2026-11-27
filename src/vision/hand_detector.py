import time
import cv2
import mediapipe as mp

from pathlib import Path
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

class HandDetector:

    def __init__(self):

        # Find the project directory
        project_root = Path(__file__).resolve().parents[2]

        # Locate mediapipe model
        model_path= project_root/"models"/"mediapipe"/"hand_landmarker.task"

        base_options= python.BaseOptions(model_asset_path= str(model_path))

        options= vision.HandLandmarkerOptions(
            base_options=base_options,running_mode=vision.RunningMode.VIDEO,num_hands=2,
            min_hand_detection_confidence=0.5,
            min_hand_presence_confidence=0.5,
            min_tracking_confidence=0.5)

        self.landmarker= vision.HandLandmarker.create_from_options(options)

        self.start_time= time.perf_counter()
        self.last_timestamp_ms= -1


    def detect(self,frame):
        
        # Converting the frame to RGB format
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # Create a MediaPipe Image object from the RGB frame
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

        # Calculate elapsed time since detector started
        elapsed_ms = int((time.perf_counter() - self.start_time) * 1000)

        # Ensure timestamp is strictly increasing
        timestamp_ms = max(
        elapsed_ms,
        self.last_timestamp_ms + 1)

        # Store timestamp for the next frame
        self.last_timestamp_ms = timestamp_ms


        # Perform hand detection in Video mode
        detection_result = self.landmarker.detect_for_video(mp_image,timestamp_ms)

        

        return detection_result
    

    '''def draw_landmarks(self, frame, detection_result):

        if not detection_result.hand_landmarks:
            return frame

        height,width, _= frame.shape

        for hand_landmarks in detection_result.hand_landmarks:
            for landmark in hand_landmarks:
                x = int(landmark.x * width)
                y = int(landmark.y * height)
                cv2.circle(frame, (x, y), 5, (0, 255, 0), -1)

        return frame'''


    def draw_landmarks(self, frame, result):

        if not result.hand_landmarks:
         return frame

        height, width, _ = frame.shape

        for i, hand_landmarks in enumerate(result.hand_landmarks):

            x_coordinates = []
            y_coordinates = []

            for landmark in hand_landmarks:

                x = int(landmark.x * width)
                y = int(landmark.y * height)


                x_coordinates.append(x)
                y_coordinates.append(y)

                cv2.circle(
                frame,
                (x, y),
                5,
                (0, 255, 0),
                -1
            )

            # Bounding box
            min_x = max(0, min(x_coordinates))
            max_x = min(width - 1, max(x_coordinates))

            min_y = max(0, min(y_coordinates))
            max_y = min(height - 1, max(y_coordinates))

            cv2.rectangle(
            frame,
            (min_x, min_y),
            (max_x, max_y),
            (255, 0, 0),
            2
            )

            # Hand label
            label = "Unknown"

            if result.handedness and i < len(result.handedness):
                label = result.handedness[i][0].category_name

            cv2.putText(
            frame,
            label,
            (min_x, max(30, min_y - 10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 0, 0),
            2
            )

        return frame    




if __name__ == "__main__":
    detector = HandDetector()
    print("Hand Detector initialized successfully.")
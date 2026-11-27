
import cv2
import joblib

from pathlib import Path
from vision.hand_detector import HandDetector
from vision.feature_extractor import FeatureExtractor
from collections import Counter, deque



def main():

    project_root = Path(__file__).resolve().parents[1]
    
    model_path = project_root/"models"/"static_sign_classifier.joblib"
    
    model = joblib.load(model_path)
    
    print("sign recognition model loaded. ")
    
    # Open the camera
    camera = cv2.VideoCapture(0)

    
    if not camera.isOpened():
        print("Error: Could not open webcam.")
        return

    detector = HandDetector()
    extractor = FeatureExtractor()

    prediction_history = deque(maxlen=5)

    print("Webcam started successfully.")
    print("Press 'q' to exit.")

    previous_hand_count = -1  # Initialize previous hand count to -1
    while True:

        sign = "No sign"
        confidence= 0.0

        # Read one frame from the webcam
        success, frame = camera.read()

        # Stop if the frame could not be read
        if not success:
            print("Error: Could not read frame.")
            break

        # Detect hands in the frame
        detection_result = detector.detect(frame)
        number_of_hands = len(
            detection_result.hand_landmarks)

        cv2.putText(
                frame,
                f"Hands detected: {number_of_hands}",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 255, 0),
                2)

        number_of_hands = len(detection_result.hand_landmarks)
        print("Detected hands:", number_of_hands, end=" | ")

        if detection_result.handedness:

            labels = []

            for handedness in detection_result.handedness:

                label = handedness[0].category_name
                labels.append(label)

            #print("Labels:", labels)

        else:

          '''print("Labels: None")

        current_hand_count = len(detection_result.hand_landmarks)

        if current_hand_count != previous_hand_count:
            print("Detected hands:", current_hand_count)
            previous_hand_count = current_hand_count'''

        if detection_result.hand_landmarks:
            features = extractor.extract(
                detection_result.hand_landmarks,
                detection_result.handedness)

           # print("Feature shape:", features.shape)
           # print("Feature range:", features.min(), features.max())

            probabilities = model.predict_proba([features])[0]
            prediction = int(probabilities.argmax())

            top_indices = probabilities.argsort()[-3:][::-1]

            print("Top 3 predictions:")
            for index in top_indices:
                print(f"Label {index}: {probabilities[index]:.3f}")

            
            prediction_history.append(int(prediction))

            # Count the votes among the last 5 predictions
            votes = Counter(prediction_history)
            smoothed_prediction, vote_count = votes.most_common(1)[0]

            smoothed_prediction = Counter(prediction_history).most_common(1)[0][0]
            
            confidence = float(probabilities[smoothed_prediction])
            # Require the same prediction in most recent frames
            stable_prediction = (smoothed_prediction
                                if vote_count >= 3
                                    else None )

            print(f"Raw label: {prediction} |" 
                  f"Smoothed_label: {smoothed_prediction}| "
                  f"Confidence: {confidence:.2f}" )

            if confidence < 0.40:
                sign = "Uncertain"
            elif prediction <= 4:
                sign = chr(ord("A") + smoothed_prediction)
            else:
                sign= str(smoothed_prediction -5)

            print("Predicted sign:", sign)

        else:
            print("No sign detected.")
            prediction_history.clear()

            #print("Feature vector shape:", features.shape)

        '''print("Number of hands:", len(detection_result.hand_landmarks))

        for i, hand_landmarks in enumerate(detection_result.hand_landmarks):
            print("Hand", i + 1,"landmarks:", len(hand_landmarks))

        if detection_result.handedness:
            for i, handedness in enumerate(detection_result.handedness):
                print("Hand", i + 1,"label:", handedness[0].category_name)'''

        """if detection_result.hand_landmarks:
            print("Number of hands:", len(detection_result.hand_landmarks))

            hand_landmarks = detection_result.hand_landmarks[0]

            print("Number of landmarks:", len(hand_landmarks))

            for index, landmark in enumerate(hand_landmarks):
                print(
            f"Landmark {index}: "
            f"x={landmark.x:.4f}, "
            f"y={landmark.y:.4f}, "
            f"z={landmark.z:.4f}"
            )

            print("-" * 50)"""

        '''if detection_result.hand_landmarks:
            hand_landmarks = detection_result.hand_landmarks[0]

            features = extractor.extract(hand_landmarks)
            
            if features is not None:
                print("Feature vector shape:", features.shape,)'''

             

        # Draw landmarks on the frame
        frame= detector.draw_landmarks(frame,detection_result)

        # Displaying the predicted signs
        cv2.putText(frame, f"Sign: {sign}",(20, 80),
                    cv2.FONT_HERSHEY_SIMPLEX,1.2,(0, 0, 255),2)
        
        
        # Display the confidence below the sign
        cv2.putText(frame, f"Confidence: {confidence:.2f}",(20, 120),
                     cv2.FONT_HERSHEY_SIMPLEX,0.7,(255,255,0),2)
        

        # Display the current frame
        cv2.imshow(
            "Real-Time Sign Language Communication and Learning Assistant",
            frame
        )

        # Exit when the user presses 'q'
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    # Release the camera
    camera.release()

    # Close all OpenCV 
    cv2.destroyAllWindows()

    

if __name__ == "__main__":
    main()


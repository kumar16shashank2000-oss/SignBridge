
import cv2
import csv
from pathlib import Path
import numpy as np  
import time

from src.data.vocabulary import VOCABULARY
from src.vision.hand_detector import HandDetector
from src.vision.feature_extractor import FeatureExtractor


SAMPLES_PER_CLASS = 60
DATASET_FILE = "dataset/raw/static_signs.csv"

print("Available signs:")

for class_id, sign_info in VOCABULARY.items():
    print(class_id, sign_info["name"],sign_info["hand_type"])


PROJECT_ROOT= Path(__file__).resolve().parents[2]

DATASET_PATH= PROJECT_ROOT/DATASET_FILE

DATASET_PATH.parent.mkdir(parents=True, exist_ok=True)

hand_detector= HandDetector()
feature_extractor= FeatureExtractor()

#print("Hand detector Initialized.")
#print("Feature Extractor intialized.")

def prepare_dataset_file():

    #print("Preparing Dataset file")
    feature_columns= []

    for i in range(126):
        feature_columns.append(f"f{i}")

    feature_columns.append("label")

    if DATASET_PATH.exists():
        print("Dataset file already exist.")
    else:
        with open(DATASET_PATH,"w",newline="")as file:
            writer= csv.writer(file)
            writer.writerow(feature_columns)
        print("Dataset file created successfully.")

    #print(feature_columns)

prepare_dataset_file()

def get_expected_hand_count(class_id):
    sign_info= VOCABULARY[class_id]
    hand_type= sign_info["hand_type"] 

    if hand_type =="one":
        return 1
    else:
        return 2

def count_existing_samples(class_id):
    with open(DATASET_PATH, "r", newline="") as file:
        reader = csv.DictReader(file)
        count = 0

        for row in reader:
            if row["label"] == str(class_id):
                count += 1

    return count


def test_hand_detection():
    camera = cv2.VideoCapture(0)

    if not camera.isOpened():
        print("Error: Could not open webcam.")
        return

    print("Webcam started. Press Q to exit.")

    current_class_id = 4
    samples_collected = count_existing_samples(current_class_id)
    countdown_start= None

    while (current_class_id < len(VOCABULARY) and samples_collected >= SAMPLES_PER_CLASS):
        
       if samples_collected >= SAMPLES_PER_CLASS:
            print("This sign already has enough samples.")
            camera.release()
            cv2.destroyAllWindows()
            return
       
       
    while True:
        success, frame = camera.read()

        if not success:
            print("Error: Could not read frame.")
            break

        countdown_remaining = None

        if countdown_start is not None:
            elapsed_time = time.time() - countdown_start
            countdown_remaining = 3 - int(elapsed_time)

            if countdown_remaining <=0:
                countdown_remaining =0

        result= hand_detector.detect(frame)
        detected_hands= len(result.hand_landmarks)

        expected_hands= get_expected_hand_count(current_class_id)

        handedness_list= result.handedness

        features= feature_extractor.extract(result.hand_landmarks,handedness_list)
        #print(features.shape)

        valid_sample = (
            detected_hands == expected_hands
            and features.shape == (126,)
            and np.isfinite(features).all())

        if countdown_start is not None and countdown_remaining ==0:

            if valid_sample:
                with open(DATASET_PATH,"a",newline="")as file:
                    writer = csv.writer(file)
                    writer.writerow(features.tolist()+[current_class_id])

                samples_collected +=1
                print(f"Sample saved: {samples_collected}/{SAMPLES_PER_CLASS}")

                if samples_collected >= SAMPLES_PER_CLASS:
                    print(f"Completed sign: {VOCABULARY[current_class_id]['name' \
                    '']}")

                    current_class_id +=1

                    if current_class_id >= len(VOCABULARY):
                        print("All SIgns COmpleted.")
                        break

                    samples_collected = count_existing_samples(current_class_id)
                    print(f"Next sign: {VOCABULARY[current_class_id]['name']}")
                    

            else:
                print("Sample not saved. Check your hand position.")

            countdown_start = None 

        
        sign_name= VOCABULARY[current_class_id]["name"]

        cv2.putText(
            frame,f"Sign: {sign_name}",(20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,1,(0, 255, 0),2)

        
        if detected_hands== expected_hands:
            status= "Hand count: CORRECT"
        else:
            status= "Incorrect hand count"

        cv2.putText(
            frame, f"Required hands: {expected_hands}",(20,80),
            cv2.FONT_HERSHEY_SIMPLEX,0.7,(255,255,255),2)

        cv2.putText(
            frame,status,(20,120),cv2.FONT_HERSHEY_SIMPLEX,0.7,
            (0,255,0) if detected_hands == expected_hands 
            else (0,0,255), 2)

        cv2.putText(frame, f"Samples: {samples_collected}/{SAMPLES_PER_CLASS}", (20, 160), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

        if countdown_remaining is not None:
            cv2.putText(frame,f"Capturing in: {countdown_remaining}",
                (20, 200),cv2.FONT_HERSHEY_SIMPLEX,0.8,(0, 255, 255),2)


        hand_detector.draw_landmarks(frame,result)

        cv2.imshow("Hand Detection Test", frame)

        key = cv2.waitKey(1) & 0xFF 

        if key == ord("q"):
            print("Exit")
            break
        elif key == 32: 
            if countdown_start is None:
                countdown_start = time.time()
                print("Countdown started ")
            else:
                print("Invalid Sample. Check hand position. ")

    camera.release()
    cv2.destroyAllWindows()

test_hand_detection()

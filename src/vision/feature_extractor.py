import numpy as np


class FeatureExtractor:

    def extract_single_hand(self,hand_landmarks):

        if not hand_landmarks:
            return None

        coordinates= np.array([[landmark.x,landmark.y,landmark.z] 
                               for landmark in hand_landmarks], dtype=np.float32)

        wrist = coordinates[0].copy()

        # making the wrist is at the origin

        coordinates = coordinates - wrist

        # Calculating the distance between each landmark and the wrist

        distances= np.max(np.linalg.norm(coordinates, axis=1))

        if distances> 0:
          
            coordinates = coordinates / distances

        features= coordinates.flatten()

        return features
    

    def extract(self, hand_landmarks_list, handedness_list):
       
        left_hand_features = np.zeros(63, dtype=np.float32)
        right_hand_features = np.zeros(63, dtype=np.float32)

        left_found=False
        right_found=False

        #  hand's landmarks and handedness to extract features 
        for hand_landmarks, handedness in zip(hand_landmarks_list, handedness_list):

            
            label= handedness[0].category_name      # Extracting the label of the hand (Left or Right)

            features= self.extract_single_hand(hand_landmarks)


            if label == "Left":
                if not left_found:
                    left_hand_features = features
                    left_found=True

            elif label =="Right":
                if not right_found:
                    right_hand_features = features
                    right_found=True

        combined_features= np.concatenate([left_hand_features, right_hand_features])        # Merging the features of both hands into a single feature vector

        return combined_features


if __name__ == "__main__":
    print("Two hand Feature Extractor initialized successfully.")
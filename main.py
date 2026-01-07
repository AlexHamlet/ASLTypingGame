import cv2
import mediapipe as mp
import numpy as np
import joblib

from asl import resolve_asl_letter

# Initialize mediapipe hands module
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(max_num_hands=2)
mp_draw = mp.solutions.drawing_utils

model = joblib.load("model/asl_knn_model.pkl")

position = (50, 50)  # x, y coordinates
font = cv2.FONT_HERSHEY_SIMPLEX
font_scale = 1
color = (0, 255, 0)  # Green in BGR
thickness = 2

# Open webcam
cap = cv2.VideoCapture(0)

def predict_asl_letter(hand_landmarks):
    """Takes MediaPipe hand landmarks and returns predicted ASL letter (A–E)"""
    if hand_landmarks is None:
        return None

    # Flatten 21 landmarks into a single 63-element list
    features = []
    for lm in hand_landmarks:
        features.extend(lm)

    # Convert to 2D array (1 sample with 63 features)
    features = np.array(features).reshape(1, -1)

    # Predict using your model
    predicted_label = model.predict(features)[0]
    return predicted_label

while True:
    success, img = cap.read()
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    results = hands.process(img_rgb)
    bubbles = []

    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            wrist = hand_landmarks.landmark[0]
            h, w, _ = img.shape
            letter = resolve_asl_letter(hand_landmarks)
            # if(letter == "A"):
            #     bubbles.append(make_word_bubble(w))
            # for bubble in bubbles:
            #     bubble.float()
            #     cv2.putText(img, bubble, (int(bubble.x), int(bubble.y)), font, font_scale, color, thickness, cv2.LINE_AA)
            cv2.putText(img, letter, (int(wrist.x * w), int(wrist.y * h)), font, font_scale, color, thickness, cv2.LINE_AA)
            mp_draw.draw_landmarks(img, hand_landmarks, mp_hands.HAND_CONNECTIONS)

    cv2.imshow("Hand Tracker", img)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()

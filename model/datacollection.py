import cv2
import mediapipe as mp
import numpy as np
import csv
import os
import typing


# Initialize MediaPipe Hands
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(static_image_mode=False, max_num_hands=1, min_detection_confidence=0.7)
print(typing.get_type_hints(mp_hands.Hands))
# mp_draw = mp.solutions.drawing_utils

# Init counts for session
counts: dict[str: int] = {'A': 0, 'B': 0, 'C': 0, 'D': 0, 'E': 0,
          'F': 0, 'G': 0, 'H': 0, 'I': 0, 'J': 0,
          'K': 0, 'L': 0, 'M': 0, 'N': 0, 'O': 0,
          'P': 0, 'Q': 0, 'R': 0, 'S': 0, 'T': 0,
          'U': 0, 'V': 0, 'W': 0, 'X': 0, 'Y': 0,
          'Z': 0,}


# Prepare Output file
csv_filename:str = 'hand_data.csv'
if not os.path.exists(csv_filename):
    with open(csv_filename, 'w', newline='') as f:
        writer = csv.writer(f)
        header = [f'{i}_{axis}' for i in range(21) for axis in ['x', 'y', 'z']] + ['label']
        writer.writerow(header)

# Start webcam
cap = cv2.VideoCapture(0)
print("Press A-Z to label hand signs. Press [ESC] to quit.")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Flip and convert
    img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(img_rgb)

    # if results.multi_hand_landmarks:
    #     for hand_landmarks in results.multi_hand_landmarks:
    #         mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

    # cv2.putText(frame, str(counts), (0, 30), cv2.FONT_HERSHEY_SIMPLEX, .5, (0,255,0), 2)
    cv2.imshow("ASL A-Z Data Collector", frame)
    key = cv2.waitKey(10) & 0xFF

    if key == 27:#Esc
        break
    elif key in [ord(c) for c in 'abcdefghijklmnopqrstuvwxyz']:
        label = chr(key).upper()
        counts[label] += 1
        print(str(counts))
        if results.multi_hand_landmarks:
            # Take the first detected hand
            hand = results.multi_hand_landmarks[0]
            landmark_row = []
            offset = np.array([0, 0, 0])
            for i, lm in enumerate(hand.landmark):
                if(i == 0):
                    offset = np.array([lm.x, lm.y, lm.z])
                landmark_row.extend(np.array([lm.x, lm.y, lm.z]) - offset)
            landmark_row.append(label)
            # Save to CSV
            with open(csv_filename, 'a', newline='') as f:
                writer = csv.writer(f)
                writer.writerow(landmark_row)
            print(f"Saved sample for {label}")

cap.release()
cv2.destroyAllWindows()

import numpy as np
import joblib

model = joblib.load("model/asl_knn_model.pkl")


def resolve_asl_letter(hand_landmarks):
    normalized_hand_landmarks = normalize_asl_letter_origin(hand_landmarks);
    letter = _predict_asl_letter(normalized_hand_landmarks)
    return letter

def _predict_asl_letter(hand_landmarks):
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

def normalize_asl_letter_origin(hand_landmarks):
    offset = np.array([0,0,0])
    newlandmarks = []
    for i, lm in enumerate(hand_landmarks.landmark):
        if(i == 0):
            offset = np.array([lm.x, lm.y, lm.z])
        newlandmarks.append(np.array([lm.x, lm.y, lm.z]) - offset)
    return newlandmarks

def flatten_asl_letter(hand_landmarks, label):
    flat_array = np.array(hand_landmarks).flatten()
    if label:
        np.append(flat_array, label)
    return flat_array

def reshape_asl_letter(hand_landmarks):
    if len(hand_landmarks == 64):
        letter = hand_landmarks[-1]
        hand_landmarks = hand_landmarks[:-1]
    ret_array = np.array(hand_landmarks).reshape(3)
    return ret_array, letter

def scale_asl_letter(hand_landmarks, scale):
    ret_array = np.array(hand_landmarks)
    ret_array * scale
    return ret_array

def mirror_asl_letter(hand_landmarks):
    landmarks = np.array(hand_landmarks)
    result = landmarks.copy()
    result[:, :1] *= -1
    return result
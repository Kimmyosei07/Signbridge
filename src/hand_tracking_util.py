
def extract_landmarks(hand_landmarks):
    """
    Extract the 21 hand landmarks as x, y, z coordinates.
    Returns 63 numerical features.
    """

    features = []

    for landmark in hand_landmarks:
        features.extend([
            landmark.x,
            landmark.y,
            landmark.z
        ])

    return features


def normalize_landmarks(hand_landmarks):
    """
    Normalize coordinates relative to the wrist.
    """

    wrist = hand_landmarks[0]

    normalized = []

    for landmark in hand_landmarks:
        normalized.extend([
            landmark.x - wrist.x,
            landmark.y - wrist.y,
            landmark.z - wrist.z
        ])

    return normalized

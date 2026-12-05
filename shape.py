import cv2
import numpy as np
import mediapipe as mp

def calculate_distance(p1, p2):
    return np.linalg.norm(np.array([p1.x - p2.x, p1.y - p2.y]))

def detect_face_shape(landmarks):
    forehead = landmarks[10]
    chin = landmarks[152]
    left_cheek = landmarks[234]
    right_cheek = landmarks[454]
    jaw_left = landmarks[172]
    jaw_right = landmarks[397]

    face_length = calculate_distance(forehead, chin)
    face_width = calculate_distance(left_cheek, right_cheek)
    jaw_width = calculate_distance(jaw_left, jaw_right)

    if abs(face_length - face_width) < 0.02:
        return "Round"
    elif face_length > face_width and abs(jaw_width - face_width) < 0.02:
        return "Oval"
    elif face_length > face_width and jaw_width < face_width:
        return "Heart"
    elif abs(jaw_width - face_width) < 0.02 and face_length > face_width:
        return "Oblong"
    elif jaw_width > face_width:
        return "Square"
    else:
        return "Unknown"

def get_hairstyle_suggestion(face_shape):
    suggestions = {
        "Round": "Layered cuts, side parts, volume at crown",
        "Oval": "Almost all styles; waves, curls, blunt cuts",
        "Square": "Side-swept bangs, textured layers",
        "Heart": "Side parts, waves, chin-length cuts",
        "Oblong": "Bangs, shoulder-length, curls or volume",
        "Diamond": "Chin-length bobs, layered styles",
        "Unknown": "Try framing styles to balance proportions"
    }
    return suggestions.get(face_shape, "Try balanced medium-length styles")

# MediaPipe setup
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(refine_landmarks=True)

cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    h, w, _ = frame.shape
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = face_mesh.process(rgb_frame)

    if result.multi_face_landmarks:
        for face_landmarks in result.multi_face_landmarks:
            lm = face_landmarks.landmark
            face_shape = detect_face_shape(lm)
            hairstyle = get_hairstyle_suggestion(face_shape)

            # Show face shape
            cv2.putText(frame, f"Face Shape: {face_shape}", (10, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 0, 255), 2)

            # Show hairstyle recommendation (wrapped to fit)
            y = 80
            for line in hairstyle.split(','):
                cv2.putText(frame, line.strip(), (10, y),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
                y += 30

    cv2.imshow("Face Shape & Hairstyle Advisor", frame)
    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()

import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import cv2
import numpy as np

cap = cv2.VideoCapture(0)
img = None
while True:
    ret, frame = cap.read()
    if not ret:
        break
    cv2.imshow('frame', frame[:, ::-1].copy())
    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break
    if key == 13: # Enter
        img = frame.copy()
        break
cap.release()
cv2.destroyAllWindows()

if img is None:
    print("No image captured.")
    exit(1)

base_options = python.BaseOptions(model_asset_path='models/hand_landmarker.task')
options = vision.HandLandmarkerOptions(base_options=base_options,
                                        running_mode=vision.RunningMode.IMAGE)
detector = vision.HandLandmarker.create_from_options(options)
image = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
result = detector.detect(image)
if not result.hand_landmarks:
    print("No hand detected.")
    exit(1)
landmarks = result.hand_landmarks[0]
h, w = img.shape[:2]

output = ""
def get_model(pairs):
    global output
    model = []
    for i, j in pairs:
        p1, p2 = landmarks[i], landmarks[j]
        pt1 = np.array([int(p1.x * w), int(p1.y * h)])
        pt2 = np.array([int(p2.x * w), int(p2.y * h)])
        d = np.linalg.norm(pt1 - pt2)
        model.append(d)
    p1, p2 = landmarks[5], landmarks[17]
    pt1 = np.array([int(p1.x * w), int(p1.y * h)])
    pt2 = np.array([int(p2.x * w), int(p2.y * h)])
    d = np.linalg.norm(pt1 - pt2)
    for i in range(len(model)):
        model[i] *= 0.048 / d
    output += "["
    for idx, ((i, j), d) in enumerate(zip(pairs, model)):
        output += f"({i}, {j}, {d})"
        if idx < len(pairs) - 1:
            output += ", "
    output += "]\n"

pointing_pairs = [(5,8), (5,17), (8,17)]
get_model(pointing_pairs)
hand_pairs = [(0,1),(0,5),(0,9),(0,13),(0,17),(1,5),(5,9),(9,13),(13,17),
          (1,2),(2,5),(2,3),(3,4),(5,6),(6,7),(7,8),(9,10),(10,11),
          (11,12),(13,14),(14,15),(15,16),(17,18),(18,19),(19,20),
          (5,18),(5,14),(17,10),(17,6)]
get_model(hand_pairs)
with open('hand_model.txt', 'w') as f:
    f.write(output)
print("Hand model saved to hand_model.txt")

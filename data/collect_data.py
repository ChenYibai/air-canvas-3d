import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import numpy as np
import cv2
import time

import ctypes
lib = ctypes.CDLL('./lib.so')

annotated_image = None
WIDTH, HEIGHT = 0, 0
FOCAL_LENGTH = 1000 # in pixels
PIXEL_TANGENT = 1 / FOCAL_LENGTH

def ROI(pts):
    x_min = np.clip(int(pts[:,0].min()) - 30, 0, WIDTH)
    x_max = np.clip(int(pts[:,0].max()) + 30, 0, WIDTH)
    y_min = np.clip(int(pts[:,1].min()) - 30, 0, HEIGHT)
    y_max = np.clip(int(pts[:,1].max()) + 30, 0, HEIGHT)
    anchor = np.array([x_min, y_min])
    sl = (slice(y_min, y_max), slice(x_min, x_max))
    size = (y_max - y_min, x_max - x_min)
    return size, anchor, sl

lib.bounded_BFS.argtypes = [
    np.ctypeslib.ndpointer(dtype=np.float32, ndim=3, flags='C_CONTIGUOUS'),
    np.ctypeslib.ndpointer(dtype=np.uint8, ndim=2, flags='C_CONTIGUOUS'),
    np.ctypeslib.ndpointer(dtype=np.uint8, ndim=2, flags='C_CONTIGUOUS'),
    ctypes.POINTER(ctypes.c_uint8), # output
    ctypes.c_int, ctypes.c_int, ctypes.c_int
] # image, lower_bound, upper_bound, output, h, w, dilate_width
lib.bounded_BFS.restype = None
def get_hand_mask(image, result, depth=0.50, method='blackscreen'):
    if not result.hand_landmarks:
        return np.zeros(image.shape[:2], dtype=np.uint8)
    landmarks = result.hand_landmarks[0]
    h, w = image.shape[:2]
    lm = np.array([[int(p.x * w), int(p.y * h)] for p in landmarks])
    lm = np.append(lm, [lm[0] + lm[17] - lm[13]], axis=0) # 21: virtual point
    size, anchor, sl = ROI(lm)
    lower_bound = np.zeros((h, w), dtype=np.uint8)
    segments = [(2,3),(3,4),(5,6),(6,7),(7,8),(9,10),(10,11),(11,12),(13,14),(14,15),(15,16),(17,18),(18,19),(19,20)]
    triangles = [(0,1,5),(1,2,5),(0,5,9),(0,9,13),(0,13,17),(0,17,21)]
    for tri in triangles:
        pts = lm[list(tri)]
        cv2.fillConvexPoly(lower_bound, pts, 255)
    for seg in segments:
        p1, p2 = lm[list(seg)]
        cv2.line(lower_bound, p1, p2, 255, 2)
    DILATE_WIDTH = 0.001
    dilate_width = int(DILATE_WIDTH / (depth * PIXEL_TANGENT)) # in pixels
    kernel_size = dilate_width * 2 + 1
    input_lower = cv2.dilate(lower_bound, np.ones((kernel_size, kernel_size), dtype=np.uint8))
    input_lower = input_lower[sl]
    if method == 'blackscreen':
        image = cv2.cvtColor(image[sl], cv2.COLOR_BGR2HSV)
        mask = (image[:, :, 2] > 120).astype(np.uint8) * 255
        mask = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN, np.ones((9, 9), dtype=np.uint8))
        mask = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), dtype=np.uint8))
    elif method == 'BFS': # For BFS pseudo labels, need to tune parameters
        upper_bound = lower_bound.copy()
        DILATE_WIDTH = np.array([0.003, 0.007]) # in meters
        dilate_width = (DILATE_WIDTH / (depth * PIXEL_TANGENT)).astype(np.int16) # in pixels
        kernel_size = dilate_width * 2 + 1
        lower_bound = cv2.dilate(lower_bound, np.ones((kernel_size[0], kernel_size[0]), dtype=np.uint8))
        upper_bound = cv2.dilate(upper_bound, np.ones((kernel_size[1], kernel_size[1]), dtype=np.uint8))
        blur = cv2.GaussianBlur(image.astype(np.float32), (3, 3), 0)
        answer = np.zeros((h, w), dtype=np.uint8)
        lib.bounded_BFS(blur, lower_bound, upper_bound, answer.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                        h, w, dilate_width[1] - dilate_width[0])
        answer = cv2.morphologyEx(answer, cv2.MORPH_CLOSE, np.ones((3, 3), dtype=np.uint8))
        # answer |= (image.sum(axis=2) > 636) & (upper_bound > 0)
        # answer = cv2.dilate(answer, np.ones((5, 5), dtype=np.uint8))
        mask = answer[sl]
    else:
        raise ValueError("Invalid method")
    return input_lower, mask, sl

idx = 497
def result_callback(result, output_image: mp.Image, timestamp_ms: int):
    global annotated_image, idx
    annotated_img = output_image.numpy_view().copy()
    annotated_img = cv2.cvtColor(annotated_img, cv2.COLOR_RGB2BGR)
    if result.hand_landmarks:
        p1 = result.hand_landmarks[0][5]
        p2 = result.hand_landmarks[0][17]
        dx = (p1.x - p2.x) * WIDTH
        dy = (p1.y - p2.y) * HEIGHT
        dz = (p1.z - p2.z) * WIDTH
        l = np.sqrt(dx*dx + dy*dy + dz*dz)
        depth = 0.048 / (l * PIXEL_TANGENT)
        lower_bound, mask, sl = get_hand_mask(annotated_img, result, method='BFS', depth=depth)
        if idx >= 99999:
            cv2.imwrite(f"data/{idx}.jpg", annotated_img[sl])
            cv2.imwrite(f"data/{idx}_GT.jpg", mask)
            cv2.imwrite(f"data/{idx}_lower.jpg", lower_bound)
        idx += 1
        annotated_img[sl] = np.where(mask[..., None] > 0, annotated_img[sl] // 2 + np.array([0, 255, 255], dtype=np.uint8) // 2, annotated_img[sl])
        annotated_img[sl] = np.where(lower_bound[..., None] > 0, annotated_img[sl] // 2 + np.array([255, 0, 0], dtype=np.uint8) // 2, annotated_img[sl])
    annotated_img = annotated_img[:, ::-1, :].copy()
    annotated_image = annotated_img

def main():
    cv2.namedWindow('Hand Landmarks', cv2.WINDOW_NORMAL)
    cv2.resizeWindow('Hand Landmarks', 640, 360)

    base_options = python.BaseOptions(model_asset_path='models/hand_landmarker.task')
    options = vision.HandLandmarkerOptions(base_options=base_options,
                                        running_mode=vision.RunningMode.LIVE_STREAM,
                                        result_callback=result_callback)
    detector = vision.HandLandmarker.create_from_options(options)

    cap = cv2.VideoCapture(0)
    start_time = int(time.time() * 1000) 
    last_timestamp = -1000
    ret, frame = cap.read()
    global WIDTH, HEIGHT
    HEIGHT, WIDTH = frame.shape[:2]
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        timestamp = int(time.time() * 1000) - start_time
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        if timestamp > last_timestamp + 250:
            detector.detect_async(image, timestamp)
            last_timestamp = timestamp
        if annotated_image is not None:
            cv2.imshow('Hand Landmarks', annotated_image)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()

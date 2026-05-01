import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import numpy as np
import sympy as sp
import cv2
import time

def pointing_pos(result):
    if not result.hand_landmarks:
        return None, False
    hand_landmarks = result.hand_landmarks[0]
    def _is_straight(indices):
        pts = [hand_landmarks[i] for i in indices]
        dirs = np.array([[pts[i].x - pts[i-1].x, pts[i].y - pts[i-1].y] for i in range(1, len(pts))])
        dirs = dirs / np.linalg.norm(dirs, axis=1, keepdims=True)
        return np.linalg.norm(dirs.mean(axis=0)) >= 0.94
    is_pointing = _is_straight([5,6,7,8]) and not _is_straight([9,10,11,12]) and \
        not _is_straight([13,14,15,16]) and not _is_straight([17,18,19,20])
    return (hand_landmarks[8].x, hand_landmarks[8].y), is_pointing

def grad_descent(grad_func, init, lr=0.01, steps=1000):
    x = np.array(init, dtype=np.float64)
    for _ in range(steps):
        grad = np.array(grad_func(*x))
        x -= lr * grad
    return x

PIXEL_TANGENT = 0.001 # tangent of angle spanned by one pixel
WIDTH, HEIGHT = 0, 0 # to be set when processing the first frame
BETA = 0.8 # smoothing factor for depth estimation
depth_ema = None
# HAND_MODEL: list of (i, j, d). i, j are landmark indices, d is distance in meters
# HAND_MODEL = [(0,5,0.078),(0,17,0.073),(5,17,0.054),(5,8,0.082),(8,17,0.103),(5,6,0.042),(8,6,0.040),(17,6,0.075)]
HAND_MODEL = [(5,8,0.074),(5,17,0.048),(8,17,0.090)]

def build_grad_func():
    hand_model_pts = list(set(i for edge in HAND_MODEL for i in edge[:2]))
    local_idx = {lm: local for local, lm in enumerate(hand_model_pts)}
    a = sp.symbols(f'a0:{len(hand_model_pts)}', real=True) # depth of keypoints, unknown
    v_symb = sp.symbols(f'v0:{len(hand_model_pts)*2}', real=True) # homogeneous coordinates of keypoints, known
    v = [sp.Matrix([v_symb[i*2], v_symb[i*2+1], 1]) for i in range(len(hand_model_pts))]
    loss = sum(((a[local_idx[i]] * v[local_idx[i]] - a[local_idx[j]] * v[local_idx[j]]).norm() - d)**2 for i, j, d in HAND_MODEL)
    grad = [sp.diff(loss, a[i]) for i in range(len(hand_model_pts))]
    return sp.lambdify(list(a) + list(v_symb), grad, 'numpy'), hand_model_pts, local_idx

def get_depth(result, grad_funcs):
    grad_func, keypoints, local_idx = grad_funcs
    if not result.hand_landmarks:
        return None
    hand_landmarks = result.hand_landmarks[0]

    p1 = hand_landmarks[5]
    p2 = hand_landmarks[17]
    dx = (p1.x - p2.x) * WIDTH
    dy = (p1.y - p2.y) * HEIGHT
    dz = (p1.z - p2.z) * WIDTH
    l = np.sqrt(dx*dx + dy*dy + dz*dz)
    est = 0.054 / (l * PIXEL_TANGENT)
    estimate = [est] * len(keypoints)
    estimate[local_idx[8]] = est - 0.06 # fingertip is usually closer to camera
    
    v = [] # homogeneous coordinates of keypoints
    for i in keypoints:
        pt = hand_landmarks[i]
        pt = to3d(pt.x * WIDTH, pt.y * HEIGHT, 1)
        v += [pt[0], pt[1]]
    v = np.array(v)
    grad_func_v = lambda *a: grad_func(*a, *v)
    opt = grad_descent(grad_func_v, estimate, lr=0.5, steps=500)
    res = opt[local_idx[8]]
    if abs(res) > 5:
        res = est
    global depth_ema
    if depth_ema is None:
        depth_ema = res
    else:
        depth_ema = BETA * depth_ema + (1 - BETA) * res
    return depth_ema

# def draw_landmarks_on_image(image, detection_result):
#     mp_hands = mp.tasks.vision.HandLandmarksConnections
#     mp_drawing = mp.tasks.vision.drawing_utils
#     mp_drawing_styles = mp.tasks.vision.drawing_styles
#     hand_landmarks_list = detection_result.hand_landmarks
#     for idx in range(len(hand_landmarks_list)):
#         hand_landmarks = hand_landmarks_list[idx]
#         mp_drawing.draw_landmarks(
#             image,
#             hand_landmarks,
#             mp_hands.HAND_CONNECTIONS,
#             mp_drawing_styles.get_default_hand_landmarks_style(),
#             mp_drawing_styles.get_default_hand_connections_style())
#     return image

def to3d(px, py, depth):
    wx = depth * PIXEL_TANGENT * (px - WIDTH / 2)
    wy = depth * PIXEL_TANGENT * (py - HEIGHT / 2)
    return np.array([wx, wy, depth])

def to2d(pt_3d):
    px = int(pt_3d[0] / pt_3d[2] / PIXEL_TANGENT + WIDTH / 2)
    py = int(pt_3d[1] / pt_3d[2] / PIXEL_TANGENT + HEIGHT / 2)
    return px, py

annotated_image = None
ALPHA = 0.7 # smoothing factor for user's drawing
points = [] # list of (x, y, z, t) in meters and seconds
ts_drawing_start = -100.
ts_last_point = -100.
point_ema = None
TRIM_TIME = 0.33 # in seconds
grad_funcs = build_grad_func() # maps a, v to grad. along with index conversion tables
def result_callback(result, output_image: mp.Image, timestamp_ms: int):
    global annotated_image, points, ts_drawing_start, ts_last_point, point_ema
    annotated_img = output_image.numpy_view()[:,:,:3].copy()
    # annotated_img = draw_landmarks_on_image(annotated_img, result)
    ts = timestamp_ms / 1000
    pt, is_pointing = pointing_pos(result) # in fractions
    if pt is not None:
        pt = int(pt[0] * WIDTH), int(pt[1] * HEIGHT) # in pixels
        depth = get_depth(result, grad_funcs) # in meters
        cv2.circle(annotated_img, pt, 5, (0, 0, 255), -1)
    if ts - ts_last_point > TRIM_TIME: # trim final part
        i = len(points) - 1
        while i >= 0 and ts_last_point - points[i][3] < TRIM_TIME:
            i -= 1
        points = points[:i+1]
    if is_pointing:
        if ts - ts_last_point > TRIM_TIME: # start a new stroke
            ts_drawing_start = ts
            point_ema = None
        ts_last_point = ts
        pt_3d = to3d(pt[0], pt[1], depth) # in meters
        pt_3d = ALPHA * point_ema + (1 - ALPHA) * pt_3d if point_ema is not None else pt_3d
        point_ema = pt_3d
        if ts - ts_drawing_start >= TRIM_TIME: # trim beginning part
            points.append(np.append(pt_3d, ts))
    for i in range(1, len(points)):
        if points[i][3] - points[i-1][3] > TRIM_TIME:
            continue
        pt1 = to2d(points[i-1]) # in pixels
        pt2 = to2d(points[i])
        if pt is None or is_pointing or points[i][2] <= depth:
            cv2.line(annotated_img, pt1, pt2, (0, 0, 255), int(2 / points[i][2]))
    annotated_img = annotated_img[:, ::-1, :].copy()
    if pt is not None:
        cv2.putText(annotated_img, f"Depth: {depth:.3f} m", (0, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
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
    last_timestamp = -1
    ret, frame = cap.read()
    global WIDTH, HEIGHT
    HEIGHT, WIDTH = frame.shape[:2]
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        timestamp = int(time.time() * 1000) - start_time
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame)
        if timestamp > last_timestamp + 50:
            detector.detect_async(image, timestamp)
            last_timestamp = timestamp
        if annotated_image is not None:
            cv2.imshow('Hand Landmarks', annotated_image)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    cap.release()
    cv2.destroyAllWindows()
    with open('trajectory.txt', 'w') as f:
        for pt in points:
            f.write(f"{pt[0]:.3f} {pt[1]:.3f} {pt[2]:.3f} {pt[3]:.3f}\n")


if __name__ == "__main__":
    main()

import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import numpy as np
import sympy as sp
import cv2
import time

import ctypes
lib = ctypes.CDLL('./lib.so')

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

def newton_GD(grad_func, loss_func, init, steps=1000):
    x = np.array(init, dtype=np.float64)
    for _ in range(steps):
        grad = np.array(grad_func(*x))
        if grad.dot(grad) == 0:
            break
        x -= loss_func(*x) * grad / grad.dot(grad)
    return x

PIXEL_TANGENT = 0.001 # tangent of angle spanned by one pixel
WIDTH, HEIGHT = 0, 0 # to be set when processing the first frame
BETA = 0.7 # smoothing factor for depth estimation
depth_ema = None
hand_model_ema = None
# HAND_MODEL: list of (i, j, d). i, j are landmark indices, d is distance in meters
# HAND_MODEL = [(0,5,0.078),(0,17,0.073),(5,17,0.054),(5,8,0.082),(8,17,0.103),(5,6,0.042),(8,6,0.040),(17,6,0.075)]
with open('hand_model.txt', 'r') as f:
    lines = f.readlines()
    POINTING_MODEL = eval(lines[0])
    HAND_MODEL = eval(lines[1])

def build_grad_func(model):
    hand_model_pts = sorted(set(i for edge in model for i in edge[:2]))
    local_idx = {lm: local for local, lm in enumerate(hand_model_pts)}
    a = sp.symbols(f'a0:{len(hand_model_pts)}', real=True) # depth of keypoints, unknown
    v_symb = sp.symbols(f'v0:{len(hand_model_pts)*2}', real=True) # homogeneous coordinates of keypoints, known
    v = [sp.Matrix([v_symb[i*2], v_symb[i*2+1], 1]) for i in range(len(hand_model_pts))]
    loss = sum(((a[local_idx[i]] * v[local_idx[i]] - a[local_idx[j]] * v[local_idx[j]]).norm() - d)**2 for i, j, d in model)
    grad = [sp.diff(loss, a[i]) for i in range(len(hand_model_pts))]
    return sp.lambdify(list(a) + list(v_symb), grad, 'numpy'), sp.lambdify(list(a) + list(v_symb), loss, 'numpy'), hand_model_pts, local_idx

def get_depth(result, grad_funcs, full_hand=False):
    grad_func, loss_func, keypoints, local_idx = grad_funcs
    if not result.hand_landmarks:
        return None
    hand_landmarks = result.hand_landmarks[0]

    p1 = hand_landmarks[5]
    p2 = hand_landmarks[17]
    dx = (p1.x - p2.x) * WIDTH
    dy = (p1.y - p2.y) * HEIGHT
    dz = (p1.z - p2.z) * WIDTH
    l = np.sqrt(dx*dx + dy*dy + dz*dz)
    est = 0.048 / (l * PIXEL_TANGENT)
    estimate = [est] * len(keypoints)
    if not full_hand:
        estimate[local_idx[8]] = est - 0.06 # fingertip is usually closer to camera
    else:
        for i in range(len(estimate)):
            estimate[i] += hand_landmarks[keypoints[i]].z * WIDTH * PIXEL_TANGENT * est
    
    v = [] # homogeneous coordinates of keypoints
    for i in keypoints:
        pt = hand_landmarks[i]
        pt = to3d(pt.x * WIDTH, pt.y * HEIGHT, 1)
        v += [pt[0], pt[1]]
    v = np.array(v)
    grad_func_v = lambda *a: grad_func(*a, *v)
    loss_func_v = lambda *a: loss_func(*a, *v)
    opt = newton_GD(grad_func_v, loss_func_v, estimate, steps=100)
    if not full_hand:
        res = opt[local_idx[8]]
        if abs(res) > 5:
            res = est
        global depth_ema
        depth_ema = BETA * depth_ema + (1 - BETA) * res if depth_ema is not None else res
        return depth_ema
    else:
        global hand_model_ema
        if np.any(np.abs(opt) > 5):
            return hand_model_ema if hand_model_ema is not None else np.array(estimate)
        hand_model_ema = BETA * hand_model_ema + (1 - BETA) * opt if hand_model_ema is not None else opt
        return hand_model_ema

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

import torch
from models.unet import UNet
from PIL import Image
from torchvision import tv_tensors
from torchvision.transforms import v2
unet_model = UNet(in_channels=4, out_channels=1)
unet_model.load_state_dict(torch.load("models/unet_model.pth"))
unet_model.eval()
# lib.bounded_BFS.argtypes = [
#     np.ctypeslib.ndpointer(dtype=np.float32, ndim=3, flags='C_CONTIGUOUS'),
#     np.ctypeslib.ndpointer(dtype=np.uint8, ndim=2, flags='C_CONTIGUOUS'),
#     np.ctypeslib.ndpointer(dtype=np.uint8, ndim=2, flags='C_CONTIGUOUS'),
#     ctypes.POINTER(ctypes.c_uint8), # output
#     ctypes.c_int, ctypes.c_int, ctypes.c_int
# ] # image, lower_bound, upper_bound, output, h, w, dilate_width
# lib.bounded_BFS.restype = None
def get_hand_mask(image, result, depth):
    if not result.hand_landmarks:
        return np.zeros(image.shape[:2], dtype=np.uint8)
    landmarks = result.hand_landmarks[0]
    h, w = image.shape[:2]
    lm = np.array([[int(p.x * w), int(p.y * h)] for p in landmarks])
    lm = np.append(lm, [lm[0] + lm[17] - lm[13]], axis=0) # 21: virtual point
    lower_bound = np.zeros((h, w), dtype=np.uint8)
    segments = [(2,3),(3,4),(5,6),(6,7),(7,8),(9,10),(10,11),(11,12),(13,14),(14,15),(15,16),(17,18),(18,19),(19,20)]
    triangles = [(0,1,5),(1,2,5),(0,5,9),(0,9,13),(0,13,17),(0,17,21)]
    for tri in triangles:
        pts = lm[list(tri)]
        cv2.fillConvexPoly(lower_bound, pts, 255)
    for seg in segments:
        p1, p2 = lm[list(seg)]
        cv2.line(lower_bound, p1, p2, 255, 2)
    # upper_bound = lower_bound.copy()
    # DILATE_WIDTH = np.array([0.003, 0.007]) # in meters
    # dilate_width = (DILATE_WIDTH / (depth * PIXEL_TANGENT)).astype(np.int16) # in pixels
    # kernel_size = dilate_width * 2 + 1
    # lower_bound = cv2.dilate(lower_bound, np.ones((kernel_size[0], kernel_size[0]), dtype=np.uint8))
    # upper_bound = cv2.dilate(upper_bound, np.ones((kernel_size[1], kernel_size[1]), dtype=np.uint8))
    # blur = cv2.GaussianBlur(image.astype(np.float32), (3, 3), 0)
    # answer = np.zeros((h, w), dtype=np.uint8)
    # lib.bounded_BFS(blur, lower_bound, upper_bound, answer.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
    #                 h, w, dilate_width[1] - dilate_width[0])
    # answer = cv2.morphologyEx(answer, cv2.MORPH_CLOSE, np.ones((3, 3), dtype=np.uint8))
    # return answer
    DILATE_WIDTH = 0.002 # in meters
    dilate_width = int(DILATE_WIDTH / (depth * PIXEL_TANGENT)) # in pixels
    kernel_size = dilate_width * 2 + 1
    lower_bound = cv2.dilate(lower_bound, np.ones((kernel_size, kernel_size), dtype=np.uint8))
    size, anchor, sl = ROI(lm, margin=30)
    lower_bound = tv_tensors.Mask(lower_bound[sl])
    image = Image.fromarray(cv2.cvtColor(image[sl], cv2.COLOR_BGR2RGB))
    transform = v2.Compose([v2.Resize((80, 80)), v2.ToTensor()])
    image, lower_bound = transform(image, lower_bound)
    lower_bound = (lower_bound > 127).unsqueeze(0).float()
    input_tensor = torch.cat([image, lower_bound], dim=0).unsqueeze(0)
    with torch.no_grad():
        output = unet_model(input_tensor).squeeze().numpy()
    output = cv2.resize(output, (size[1], size[0]), interpolation=cv2.INTER_LINEAR)
    mask = (output > 0).astype(np.uint8) * 255
    answer = np.zeros((h, w), dtype=np.uint8)
    answer[sl] = mask
    return answer

def ROI(pts, margin=10):
    x_min = np.clip(int(pts[:,0].min()) - margin, 0, WIDTH)
    x_max = np.clip(int(pts[:,0].max()) + margin, 0, WIDTH)
    y_min = np.clip(int(pts[:,1].min()) - margin, 0, HEIGHT)
    y_max = np.clip(int(pts[:,1].max()) + margin, 0, HEIGHT)
    anchor = np.array([x_min, y_min])
    sl = (slice(y_min, y_max), slice(x_min, x_max))
    size = (y_max - y_min, x_max - x_min)
    return size, anchor, sl

def get_depth_map(result, vertex_depths, hand_mask):
    pts = np.array([[int(p.x * WIDTH), int(p.y * HEIGHT)] for p in result.hand_landmarks[0]])
    out = np.full(hand_mask.shape, 1001., dtype=np.float32)
    pts = np.append(pts, [pts[0] + pts[17] - pts[13]], axis=0) # 21: virtual point
    def _linear_depth_map(pts, depths, size):
        A = np.array([[pts[i][0], pts[i][1], depths[i], 1] for i in range(3)])
        _, _, VT = np.linalg.svd(A)
        alpha = VT[-1]
        alpha /= np.maximum(np.abs(alpha[2]), 1e-4)
        if alpha[2] > 0:
            alpha = -alpha
        xv, yv = np.meshgrid(np.arange(size[1]), np.arange(size[0]))
        return (alpha[0] * xv + alpha[1] * yv + alpha[3])
    def _overlay_depth_map(bounding_pts, plane_pts, depths):
        nonlocal out
        size, anchor, sl = ROI(bounding_pts)
        if size[0] == 0 or size[1] == 0:
            return
        lmap = _linear_depth_map(plane_pts - anchor, depths, size)
        mask = np.zeros(size, dtype=np.uint8)
        cv2.fillConvexPoly(mask, bounding_pts - anchor, 255)
        out[sl] = np.where(mask > 0, np.minimum(out[sl], lmap), out[sl])
    palm_pts = pts[[0, 5, 9, 13, 17, 21]].copy() # dilate palm polygon
    palm_pts[0] += (pts[0] - pts[5]) // 4
    palm_pts[4] += pts[17] - pts[13]
    palm_pts[5] += (pts[21] - pts[13]) // 5
    _overlay_depth_map(palm_pts, pts[[0, 5, 17]], vertex_depths[[0, 5, 17]])
    triangles = [[0,1,5], [1,2,5], [2,3,5]] # triangular faces
    for tri in triangles:
        tri_pts = pts[tri].copy()
        tri_pts += (tri_pts - pts[5]) // 4 # dilate triangle
        _overlay_depth_map(tri_pts, pts[tri], vertex_depths[tri])
    FINGER_WIDTH = 0.018 # in meters
    segments = [(2,3),(3,4),(5,6),(6,7),(7,8),(9,10),(10,11),(11,12),(13,14),(14,15),(15,16),(17,18),(18,19),(19,20)]
    _rot_90 = lambda v: np.array([-v[1], v[0]])
    for i, j in segments:
        half_w = FINGER_WIDTH / (vertex_depths[i] * PIXEL_TANGENT) / 2
        seg_pts = pts[[i, j]].copy()
        if j % 4 == 0: # dilate fingertip segment
            seg_pts[1] += (seg_pts[1] - seg_pts[0]) // 2
        vec = _rot_90(seg_pts[1] - seg_pts[0])
        if vec.dot(vec) == 0:
            continue
        vec = (vec / np.linalg.norm(vec) * half_w).astype(np.int32)
        rec = np.array([seg_pts[0] - vec, seg_pts[0] + vec, seg_pts[1] + vec, seg_pts[1] - vec])
        plane_pts = np.array([seg_pts[0] - vec, seg_pts[0] + vec, pts[j]])
        _overlay_depth_map(rec, plane_pts, vertex_depths[[i, i, j]]) # rectangular face of finger segment
    eroded = cv2.erode(out, np.ones((5, 5), dtype=np.float32))
    out = np.where((out > 1000) & hand_mask, eroded, out)
    out = np.minimum(out, vertex_depths.max() + 0.01)
    return out

annotated_image = None
ALPHA = 0.7 # smoothing factor for user's drawing
points = [] # list of (x, y, z, t) in meters and seconds
ts_drawing_start = -100.
ts_last_point = -100.
point_ema = None
TRIM_TIME = 0.3 # in seconds
RELEASE_TIME = 0.5 # in seconds
pointing_grad_funcs = build_grad_func(POINTING_MODEL) # grad(a,v), loss(a,v), index tables
grad_funcs = build_grad_func(HAND_MODEL)
def result_callback(result, output_image: mp.Image, timestamp_ms: int):
    ts_callback_start = int(time.time() * 1000) # for FPS calculation only
    global annotated_image, points, ts_drawing_start, ts_last_point, point_ema
    annotated_img = output_image.numpy_view().copy()
    annotated_img = cv2.cvtColor(annotated_img, cv2.COLOR_RGB2BGR)
    # annotated_img = draw_landmarks_on_image(annotated_img, result)
    ts = timestamp_ms / 1000
    pt, is_pointing = pointing_pos(result) # in fractions
    if pt is not None:
        pt = int(pt[0] * WIDTH), int(pt[1] * HEIGHT) # in pixels
        depth = get_depth(result, pointing_grad_funcs) # in meters
        hand_mask = get_hand_mask(annotated_img, result, depth).astype(bool)
        annotated_img = np.where(hand_mask[:,:,None], annotated_img // 2 + np.array([255, 0, 0], dtype=np.uint8) // 2, annotated_img)
        vertex_depths = get_depth(result, grad_funcs, full_hand=True)
        depth_map = get_depth_map(result, vertex_depths, hand_mask)
        cv2.circle(annotated_img, pt, 5, (0, 0, 255), -1)
    if ts - ts_last_point > RELEASE_TIME: # trim final part
        i = len(points) - 1
        while i >= 0 and ts_last_point - points[i][3] < TRIM_TIME:
            i -= 1
        points = points[:i+1]
    if is_pointing:
        if ts - ts_last_point > RELEASE_TIME: # start a new stroke
            ts_drawing_start = ts
            point_ema = None
        ts_last_point = ts
        pt_3d = to3d(pt[0], pt[1], depth) # in meters
        pt_3d = ALPHA * point_ema + (1 - ALPHA) * pt_3d if point_ema is not None else pt_3d
        point_ema = pt_3d
        if ts - ts_drawing_start >= TRIM_TIME: # trim beginning part
            points.append(np.append(pt_3d, ts))
    _is_occluded = lambda p, d: 0 <= p[0] < WIDTH and 0 <= p[1] < HEIGHT and hand_mask[p[1], p[0]] and d > depth_map[p[1], p[0]]
    for i in range(1, len(points)): # render
        if points[i][3] - points[i-1][3] > RELEASE_TIME:
            continue
        pt1 = to2d(points[i-1]) # in pixels
        pt2 = to2d(points[i])
        if pt is None or not _is_occluded(pt1, points[i-1][2]) and not _is_occluded(pt2, points[i][2]):
            cv2.line(annotated_img, pt1, pt2, (0, 0, 255), int(2 / points[i][2]))
        else:
            size, anchor, sl = ROI(np.array([pt1, pt2]))
            drawing = np.zeros(size, dtype=np.uint8)
            cv2.line(drawing, pt1 - anchor, pt2 - anchor, 255, int(2 / points[i][2]))
            annotated_img[sl][~hand_mask[sl] & (drawing > 0)] = np.array([0, 0, 255], dtype=np.uint8)
    annotated_img = annotated_img[:, ::-1, :].copy()
    if pt is not None:
        cv2.putText(annotated_img, f"Depth: {depth:.3f} m, Latency: {int(time.time() * 1000) - ts_callback_start} ms", (0, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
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
        if timestamp > last_timestamp + 50: # capped at 20 FPS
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

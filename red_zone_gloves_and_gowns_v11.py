# pose detection, PPE detection, entry detection, csv log of entries, majority window PPE assignment, raw and annotated video saved 
import warnings
warnings.filterwarnings("ignore", category=FutureWarning)

import cv2
import numpy as np
import os
import sys
import json
import threading
import time
from datetime import datetime
from dataclasses import dataclass, field
from typing import List, Tuple, Dict, Optional
from ultralytics import YOLO
import csv
import torch

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

YOLO_DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"


@dataclass
class Point:
    x: int
    y: int

    def as_tuple(self) -> Tuple[int, int]:
        return (self.x, self.y)


@dataclass
class BoundingBox:
    x1: int
    y1: int
    x2: int
    y2: int

    @property
    def center(self) -> 'Point':
        return Point((self.x1 + self.x2) // 2, (self.y1 + self.y2) // 2)

    @property
    def width(self) -> int:
        return self.x2 - self.x1

    @property
    def height(self) -> int:
        return self.y2 - self.y1

    def as_tuple(self) -> Tuple[int, int, int, int]:
        return (self.x1, self.y1, self.x2, self.y2)


@dataclass
class Person:
    bbox: BoundingBox
    landmarks: List[Tuple[int, int]]
    confidence: float = 1.0
    track_id: int = -1

    @property
    def center(self) -> Point:
        return self.bbox.center


@dataclass
class AppState:
    room_glove: int = 0
    room_gown: int = 0
    room_both: int = 0
    room_none: int = 0

    zone_glove: int = 0
    zone_gown: int = 0
    zone_both: int = 0
    zone_none: int = 0

    person_trackers: Dict[int, Dict] = field(default_factory=dict)

    polygon_points: List[Point] = field(default_factory=list)

    recording: bool = False
    video_writer: Optional[cv2.VideoWriter] = None
    raw_video_writer: Optional[cv2.VideoWriter] = None
    record_start_time: float = 0.0
    record_frames_written: int = 0
    csv_file: Optional[object] = None
    csv_writer: Optional[object] = None
    csv_path: str = ""
    cursor_pos: Point = field(default_factory=lambda: Point(0, 0))

    manual_blur_mode: bool = False
    manual_blur_boxes: list = field(default_factory=list)
    blur_drag_state: str = "idle"
    blur_drag_box_idx: int = -1
    blur_drag_corner: int = -1
    blur_drag_offset: tuple = (0, 0)
    blur_draw_start: tuple = (0, 0)


class Config:
    POSE_MODEL_PATH  = "yolo26n-pose.pt"
    PPE_MODEL_PATH   = "C:/Users/chowd/runs/detect/train4/weights/best.pt"
    PPE_CLASSES      = ["blue glove", "blue gown", "yellow gown"]

    FRAME_WIDTH           = 720
    FRAME_HEIGHT          = 540
    CAPTURE_WIDTH         = FRAME_WIDTH
    CAPTURE_HEIGHT        = FRAME_HEIGHT

    LEGACY_FRAME_WIDTH    = 720
    LEGACY_FRAME_HEIGHT   = 540
    UI_SCALE              = FRAME_WIDTH / LEGACY_FRAME_WIDTH

    TRACKER_CONFIG           = "bytetrack.yaml"
    EDGE_MARGIN              = round(50 * UI_SCALE)
    TRACKER_PRUNE_FRAMES     = 300
    PERSON_DEDUP_IOU         = 0.45

    ZONE_HYSTERESIS_MARGIN = round(15 * UI_SCALE)
    ZONE_CONFIRM_WINDOW    = 10
    ZONE_CONFIRM_RATIO     = 0.7

    ROOM_HYSTERESIS_MARGIN = round(15 * UI_SCALE)
    ROOM_CONFIRM_WINDOW    = 10
    ROOM_CONFIRM_RATIO     = 0.7

    PPE_TALLY_FRAMES     = 20
    PPE_TALLY_THRESHOLD  = 15

    GOWN_MARGIN_RATIO    = 0.35
    HAND_EXTENSION_RATIO = 0.35
    GLOVE_RADIUS_RATIO   = 0.6
    GLOVE_MIN_RADIUS     = round(40 * UI_SCALE)
    GOWN_RADIUS  = round(120 * UI_SCALE)
    GLOVE_RADIUS = round(160 * UI_SCALE)

    POSE_CONFIDENCE          = 0.4
    POSE_KEYPOINT_CONFIDENCE = 0.5
    POSE_IOU        = 0.15
    PPE_CONFIDENCE  = 0.15
    PPE_IOU         = 0.3

    OUTPUT_FOLDER   = "recordings"
    POLYGON_FILE    = "polygon.json"

    RECORD_FPS            = 10.0
    RECORD_MAX_CATCHUP    = 20

    CAMERA_MAX_CONSECUTIVE_FAILURES = 30
    CAMERA_RETRY_DELAY              = 0.05

    BUTTON_SIZE        = (round(120 * UI_SCALE), round(40 * UI_SCALE))
    RECORD_BUTTON_POS  = Point(round(10 * UI_SCALE), round(10 * UI_SCALE))
    RESET_BUTTON_POS   = Point(round(150 * UI_SCALE), round(10 * UI_SCALE))
    CLEAR_ZONE_BUTTON_POS = Point(round(290 * UI_SCALE), round(10 * UI_SCALE))
    BLUR_BUTTON_POS    = Point(round(10 * UI_SCALE), round(58 * UI_SCALE))

    COLORS = {
        'ppe_detection':          (255, 0,   255),
        'skeleton':               (255, 255,  0),
        'cursor':                 (0,   0,   255),
        'polygon':                (0,   0,   255),
        'polygon_fill':           (0,   0,   255),
        'polygon_point':          (0,   0,   255),
        'polygon_point_last':     (0,   255,  0),
        'record_button_active':   (0,   0,   255),
        'record_button_inactive': (200, 200, 200),
        'reset_button':           (100, 100, 100),
        'blur_button_active':     (180,  90,   0),
        'blur_button_inactive':   (100, 100, 100),
        'blur_box':               (255, 165,   0),
        'blur_handle':            (255, 255, 255),
    }
    BLUR_HANDLE_RADIUS = round(6 * UI_SCALE)
    BLUR_HANDLE_HIT    = round(12 * UI_SCALE)

    FACE_MODEL_PATH        = os.path.join(_SCRIPT_DIR, "models", "face_detection_yunet_2023mar.onnx")
    FACE_CONFIDENCE        = 0.6
    FACE_NMS_THRESHOLD     = 0.3
    FACE_TOP_K             = 5000
    FACE_BLUR_MARGIN_RATIO = 0.25


def _s(v: float) -> int:
    return max(1, int(round(v * Config.UI_SCALE)))


def _fs(v: float) -> float:
    return v * Config.UI_SCALE


class PPEDetector:
    def __init__(self):
        self.pose_model = YOLO(Config.POSE_MODEL_PATH)
        self.ppe_model  = YOLO(Config.PPE_MODEL_PATH)

    def detect_people(self, frame: np.ndarray) -> List[Person]:
        people = []
        try:
            results = self.pose_model.track(
                frame, imgsz=640,
                conf=Config.POSE_CONFIDENCE,
                iou=Config.POSE_IOU,
                tracker=Config.TRACKER_CONFIG,
                persist=True,
                verbose=False,
                device=YOLO_DEVICE
            )
            for r in results:
                if r.boxes is None or r.keypoints is None:
                    continue

                boxes = r.boxes.xyxy.cpu().numpy()
                keypoints = r.keypoints.xy.cpu().numpy()
                box_conf = (r.boxes.conf.cpu().numpy() if r.boxes.conf is not None
                            else np.ones(len(boxes), dtype=np.float32))
                if r.boxes.id is not None:
                    track_ids = r.boxes.id.int().cpu().numpy()
                else:
                    track_ids = np.full(len(boxes), -1, dtype=np.int64)

                if r.keypoints.conf is not None:
                    kps_conf = r.keypoints.conf.cpu().numpy()
                else:
                    kps_conf = np.ones(keypoints.shape[:2], dtype=np.float32)

                for i in range(min(len(boxes), len(keypoints))):
                    box = boxes[i]
                    kps = keypoints[i]
                    confs = kps_conf[i]

                    bbox = BoundingBox(int(box[0]), int(box[1]),
                                       int(box[2]), int(box[3]))

                    landmarks = []
                    for (x, y), c in zip(kps, confs):
                        if c > Config.POSE_KEYPOINT_CONFIDENCE:
                            landmarks.append((int(x), int(y)))
                        else:
                            landmarks.append((0, 0))
                    if len(landmarks) < 17:
                        landmarks.extend([(0, 0)] * (17 - len(landmarks)))

                    people.append(Person(bbox=bbox, landmarks=landmarks,
                                          confidence=float(box_conf[i]),
                                          track_id=int(track_ids[i])))

        except Exception:
            pass
        return self._deduplicate_people(people)

    @staticmethod
    def _bbox_iou(a: BoundingBox, b: BoundingBox) -> float:
        ix1, iy1 = max(a.x1, b.x1), max(a.y1, b.y1)
        ix2, iy2 = min(a.x2, b.x2), min(a.y2, b.y2)
        iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
        inter = iw * ih
        if inter == 0:
            return 0.0
        area_a = max(0, a.x2 - a.x1) * max(0, a.y2 - a.y1)
        area_b = max(0, b.x2 - b.x1) * max(0, b.y2 - b.y1)
        union = area_a + area_b - inter
        return inter / union if union > 0 else 0.0

    @staticmethod
    def _deduplicate_people(people: List[Person]) -> List[Person]:
        ordered = sorted(people, key=lambda p: p.confidence, reverse=True)
        kept: List[Person] = []
        for person in ordered:
            if any(PPEDetector._bbox_iou(person.bbox, k.bbox) > Config.PERSON_DEDUP_IOU
                   for k in kept):
                continue
            kept.append(person)
        return kept

    def detect_ppe_batch(self, frame: np.ndarray,
                         rois: List[Tuple[int, int, int, int]]) -> List[List]:
        results_per_roi: List[List] = [[] for _ in rois]
        if not rois:
            return results_per_roi
        try:
            crops = []
            crop_origin = []
            for i, (x1, y1, x2, y2) in enumerate(rois):
                if (x2 <= x1 or y2 <= y1 or x1 < 0 or y1 < 0
                        or x2 > frame.shape[1] or y2 > frame.shape[0]):
                    continue
                crop = frame[y1:y2, x1:x2]
                if crop.size == 0:
                    continue
                crops.append(crop)
                crop_origin.append((i, x1, y1))

            if not crops:
                return results_per_roi

            results = self.ppe_model(
                crops, imgsz=320,
                conf=Config.PPE_CONFIDENCE,
                iou=Config.PPE_IOU,
                verbose=False,
                device=YOLO_DEVICE
            )

            for (roi_idx, ox, oy), r in zip(crop_origin, results):
                if r.boxes is None:
                    continue
                for box in r.boxes:
                    cls = r.names[int(box.cls[0])]
                    if cls in Config.PPE_CLASSES:
                        px1, py1, px2, py2 = map(int, box.xyxy[0])
                        results_per_roi[roi_idx].append((
                            BoundingBox(px1 + ox, py1 + oy, px2 + ox, py2 + oy),
                            cls
                        ))
        except Exception:
            pass
        return results_per_roi


class FaceBlurDetector:

    def __init__(self):
        self.detector = cv2.FaceDetectorYN_create(
            Config.FACE_MODEL_PATH, "",
            (Config.FRAME_WIDTH, Config.FRAME_HEIGHT),
            Config.FACE_CONFIDENCE,
            Config.FACE_NMS_THRESHOLD,
            Config.FACE_TOP_K,
        )
        self._try_enable_cuda()

    def _try_enable_cuda(self):
        try:
            if cv2.cuda.getCudaEnabledDeviceCount() > 0:
                self.detector.setBackendAndTarget(
                    cv2.dnn.DNN_BACKEND_CUDA, cv2.dnn.DNN_TARGET_CUDA
                )
        except Exception:
            pass

    def blur_faces(self, frame: np.ndarray) -> Tuple[np.ndarray, List[BoundingBox]]:
        blurred_boxes: List[BoundingBox] = []
        try:
            _, faces = self.detector.detect(frame)
        except Exception:
            return frame, blurred_boxes
        if faces is None:
            return frame, blurred_boxes

        h, w = frame.shape[:2]
        for face in faces:
            x, y, fw, fh = face[0], face[1], face[2], face[3]
            mx, my = fw * Config.FACE_BLUR_MARGIN_RATIO, fh * Config.FACE_BLUR_MARGIN_RATIO
            x1 = max(int(x - mx), 0)
            y1 = max(int(y - my), 0)
            x2 = min(int(x + fw + mx), w)
            y2 = min(int(y + fh + my), h)
            if x2 <= x1 or y2 <= y1:
                continue
            roi = frame[y1:y2, x1:x2]
            if roi.size == 0:
                continue
            ksize = max(51, (min(x2 - x1, y2 - y1) // 10) * 2 + 1)
            frame[y1:y2, x1:x2] = cv2.GaussianBlur(roi, (ksize, ksize), 30)
            blurred_boxes.append(BoundingBox(x1, y1, x2, y2))
        return frame, blurred_boxes


class ZoneTracker:

    @staticmethod
    def _valid_landmark(landmarks: List[Tuple[int, int]], i: int) -> Optional[Tuple[int, int]]:
        if i >= len(landmarks):
            return None
        x, y = landmarks[i]
        return (x, y) if x > 5 and y > 5 else None

    @staticmethod
    def polygon_as_np(points: List[Point]) -> np.ndarray:
        return np.array([p.as_tuple() for p in points], np.int32)

    @staticmethod
    def resolve_hysteresis_state(prev: bool, distance: Optional[float], margin: float) -> bool:
        if distance is None:
            return prev
        if distance >= margin:
            return True
        if distance <= -margin:
            return False
        return prev

    @staticmethod
    def rolling_vote(history: list, raw: bool, window: int, ratio: float, prev_confirmed):
        history.append(raw)
        if len(history) > window:
            del history[:len(history) - window]
        true_ratio = sum(history) / len(history)
        if true_ratio >= ratio:
            return True
        if true_ratio <= (1 - ratio):
            return False
        return prev_confirmed

    @staticmethod
    def tally_category(tally: list, reading, max_frames: int, threshold: int,
                       default, prev_locked):
        if prev_locked is not None:
            return prev_locked
        if len(tally) < max_frames:
            tally.append(reading)
        if len(tally) < max_frames:
            return None
        counts: Dict = {}
        for r in tally:
            counts[r] = counts.get(r, 0) + 1
        best_value, best_count = max(counts.items(), key=lambda kv: kv[1])
        return best_value if best_count >= threshold else default

    @staticmethod
    def edge_signed_distance(bbox: BoundingBox, frame_w: int, frame_h: int) -> float:
        m = Config.EDGE_MARGIN
        return max(m - bbox.x1, m - (frame_w - bbox.x2))

    @staticmethod
    def zone_signed_distance(landmarks: List[Tuple[int, int]],
                              poly_np: Optional[np.ndarray]) -> Optional[float]:
        if poly_np is None:
            return None
        best = None
        for i in range(5, min(len(landmarks), 17)):
            pt = ZoneTracker._valid_landmark(landmarks, i)
            if pt is not None:
                d = cv2.pointPolygonTest(poly_np, (float(pt[0]), float(pt[1])), True)
                if best is None or d > best:
                    best = d
        return best

    @staticmethod
    def _torso_region(landmarks: List[Tuple[int, int]]):
        l_sh = ZoneTracker._valid_landmark(landmarks, 5)
        r_sh = ZoneTracker._valid_landmark(landmarks, 6)
        l_hip = ZoneTracker._valid_landmark(landmarks, 11)
        r_hip = ZoneTracker._valid_landmark(landmarks, 12)

        if not (l_sh and r_sh):
            lone = l_sh or r_sh
            return None, (Config.GOWN_RADIUS if lone else None), lone

        scale = np.hypot(r_sh[0] - l_sh[0], r_sh[1] - l_sh[1])
        est_len = scale * 1.3
        hip_l = l_hip or (l_sh[0], l_sh[1] + est_len)
        hip_r = r_hip or (r_sh[0], r_sh[1] + est_len)
        region = np.array([l_sh, r_sh, hip_r, hip_l], dtype=np.float32)
        return region, scale, None

    @staticmethod
    def _hand_estimates(landmarks: List[Tuple[int, int]]):
        hands = []
        for wrist_i, elbow_i in ((9, 7), (10, 8)):
            wrist = ZoneTracker._valid_landmark(landmarks, wrist_i)
            elbow = ZoneTracker._valid_landmark(landmarks, elbow_i)
            if wrist is None:
                continue
            if elbow is not None:
                fx, fy = wrist[0] - elbow[0], wrist[1] - elbow[1]
                forearm_len = np.hypot(fx, fy)
                if forearm_len > 1e-3:
                    ux, uy = fx / forearm_len, fy / forearm_len
                    ext = forearm_len * Config.HAND_EXTENSION_RATIO
                    hand_pt = (wrist[0] + ux * ext, wrist[1] + uy * ext)
                    radius = max(forearm_len * Config.GLOVE_RADIUS_RATIO,
                                 Config.GLOVE_MIN_RADIUS)
                    hands.append((hand_pt, radius))
                    continue
            hands.append((wrist, Config.GLOVE_RADIUS))
        return hands

    @staticmethod
    def person_ppe_type(person_bbox: BoundingBox,
                        landmarks: List[Tuple[int, int]],
                        ppe_boxes) -> Tuple[bool, bool]:
        has_glove = False
        has_gown  = False

        torso_region, torso_scale, lone_shoulder = ZoneTracker._torso_region(landmarks)
        torso_margin = (torso_scale or Config.GOWN_RADIUS) * Config.GOWN_MARGIN_RATIO
        hands = ZoneTracker._hand_estimates(landmarks)

        for ppe_box, cls in ppe_boxes:
            ppe_cx = (ppe_box.x1 + ppe_box.x2) / 2.0
            ppe_cy = (ppe_box.y1 + ppe_box.y2) / 2.0

            if "gown" in cls and not has_gown:
                if torso_region is not None:
                    d = cv2.pointPolygonTest(torso_region, (ppe_cx, ppe_cy), True)
                    if d >= -torso_margin:
                        has_gown = True
                elif lone_shoulder is not None:
                    if np.hypot(ppe_cx - lone_shoulder[0],
                                ppe_cy - lone_shoulder[1]) < Config.GOWN_RADIUS:
                        has_gown = True

            elif "glove" in cls and not has_glove:
                for hand_pt, radius in hands:
                    if np.hypot(ppe_cx - hand_pt[0], ppe_cy - hand_pt[1]) < radius:
                        has_glove = True
                        break

        return has_glove, has_gown


class Visualizer:

    @staticmethod
    def draw_polygon(frame: np.ndarray, points: List[Point]) -> None:
        if len(points) < 1:
            return

        if len(points) == 4:
            pts_np = ZoneTracker.polygon_as_np(points)
            x_min = max(0, int(pts_np[:, 0].min()))
            y_min = max(0, int(pts_np[:, 1].min()))
            x_max = min(frame.shape[1], int(pts_np[:, 0].max()))
            y_max = min(frame.shape[0], int(pts_np[:, 1].max()))
            if x_max > x_min and y_max > y_min:
                roi = frame[y_min:y_max, x_min:x_max]
                overlay = roi.copy()
                local_pts = pts_np - [x_min, y_min]
                cv2.fillPoly(overlay, [local_pts], Config.COLORS['polygon_fill'])
                cv2.addWeighted(overlay, 0.18, roi, 0.82, 0, roi)
            cv2.polylines(frame, [pts_np], True,
                          Config.COLORS['polygon'], _s(2))

        for i in range(len(points) - 1):
            cv2.line(frame, points[i].as_tuple(), points[i+1].as_tuple(),
                     Config.COLORS['polygon'], _s(2))

        for i, pt in enumerate(points):
            is_last = (i == len(points) - 1 and len(points) < 4)
            color  = Config.COLORS['polygon_point_last'] if is_last else Config.COLORS['polygon_point']
            radius = _s(8) if is_last else _s(6)
            cv2.circle(frame, pt.as_tuple(), radius, color, -1)

        if len(points) < 4:
            remaining = 4 - len(points)
            cv2.putText(frame,
                        f"Click {remaining} more point{'s' if remaining > 1 else ''} to define Red Zone",
                        (_s(200), _s(55)), cv2.FONT_HERSHEY_SIMPLEX, _fs(0.55),
                        (0, 200, 255), _s(2))

    @staticmethod
    def draw_skeleton(frame: np.ndarray,
                      landmarks: List[Tuple[int, int]]) -> np.ndarray:
        if len(landmarks) < 17:
            return frame

        UPPER = [
            (5, 7), (7, 9), (6, 8), (8, 10),
            (5, 6), (5, 11), (6, 12), (11, 12),
        ]
        LEGS = [(11, 13), (13, 15), (12, 14), (14, 16)]

        def visible(i):
            return landmarks[i] != (0, 0)

        for s, e in UPPER:
            if visible(s) and visible(e):
                cv2.line(frame, landmarks[s], landmarks[e], Config.COLORS['skeleton'], _s(2))

        for s, e in LEGS:
            if visible(s) and visible(e):
                x1, y1 = landmarks[s]; x2, y2 = landmarks[e]
                if abs(y2 - y1) > abs(x2 - x1):
                    cv2.line(frame, (x1, y1), (x2, y2),
                             Config.COLORS['skeleton'], _s(2))
        return frame

    @staticmethod
    def blur_head(frame: np.ndarray,
                  landmarks: List[Tuple[int, int]]) -> np.ndarray:
        head_pts = [ZoneTracker._valid_landmark(landmarks, i)
                    for i in range(min(5, len(landmarks)))]
        head_pts = [pt for pt in head_pts if pt is not None]
        if len(head_pts) < 2:
            return frame

        xs, ys = zip(*head_pts)
        x1 = max(min(xs) - _s(20), 0);  x2 = min(max(xs) + _s(20), frame.shape[1])
        y1 = max(min(ys) - _s(40), 0);  y2 = min(max(ys) + _s(20), frame.shape[0])
        if y2 > y1 and x2 > x1:
            roi = frame[y1:y2, x1:x2]
            if roi.size > 0:
                k = _s(51) | 1
                frame[y1:y2, x1:x2] = cv2.GaussianBlur(roi, (k, k), 30)
        return frame

    @staticmethod
    def draw_buttons(frame: np.ndarray, state: AppState) -> None:
        rec_color = (Config.COLORS['record_button_active']
                     if state.recording
                     else Config.COLORS['record_button_inactive'])
        rp = Config.RECORD_BUTTON_POS
        bs = Config.BUTTON_SIZE
        cv2.rectangle(frame, rp.as_tuple(),
                      (rp.x + bs[0], rp.y + bs[1]), rec_color, -1)
        cv2.putText(frame, "REC" if state.recording else "RECORD",
                    (rp.x + _s(10), rp.y + _s(28)),
                    cv2.FONT_HERSHEY_SIMPLEX, _fs(0.7), (255, 255, 255), _s(2))

        rsp = Config.RESET_BUTTON_POS
        cv2.rectangle(frame, rsp.as_tuple(),
                      (rsp.x + bs[0], rsp.y + bs[1]),
                      Config.COLORS['reset_button'], -1)
        cv2.putText(frame, "RESET", (rsp.x + _s(15), rsp.y + _s(28)),
                    cv2.FONT_HERSHEY_SIMPLEX, _fs(0.7), (255, 255, 255), _s(2))

        if len(state.polygon_points) > 0:
            cp = Config.CLEAR_ZONE_BUTTON_POS
            cv2.rectangle(frame, cp.as_tuple(), (cp.x + bs[0], cp.y + bs[1]),
                          (60, 60, 160), -1)
            cv2.putText(frame, "CLR ZONE", (cp.x + _s(5), cp.y + _s(25)),
                        cv2.FONT_HERSHEY_SIMPLEX, _fs(0.6), (255, 255, 255), _s(2))

        bp = Config.BLUR_BUTTON_POS
        blur_col = (Config.COLORS['blur_button_active']
                    if state.manual_blur_mode
                    else Config.COLORS['blur_button_inactive'])
        cv2.rectangle(frame, bp.as_tuple(),
                      (bp.x + Config.BUTTON_SIZE[0], bp.y + Config.BUTTON_SIZE[1]),
                      blur_col, -1)
        label = "BLUR ON" if state.manual_blur_mode else "BLUR BOX"
        cv2.putText(frame, label, (bp.x + _s(8), bp.y + _s(28)),
                    cv2.FONT_HERSHEY_SIMPLEX, _fs(0.65), (255, 255, 255), _s(2))

    @staticmethod
    def draw_manual_blur_boxes(frame: np.ndarray, state: 'AppState') -> np.ndarray:
        h, w = frame.shape[:2]
        for idx, box in enumerate(state.manual_blur_boxes):
            x1, y1, x2, y2 = box
            x1c, y1c = max(0, x1), max(0, y1)
            x2c, y2c = min(w, x2), min(h, y2)
            if x2c > x1c and y2c > y1c:
                roi = frame[y1c:y2c, x1c:x2c]
                if roi.size > 0:
                    ksize = max(51, ((min(x2c-x1c, y2c-y1c) // 10) * 2) + 1)
                    frame[y1c:y2c, x1c:x2c] = cv2.GaussianBlur(roi, (ksize, ksize), 30)

            cv2.rectangle(frame, (x1, y1), (x2, y2), Config.COLORS['blur_box'], _s(2))

            if state.manual_blur_mode:
                for cx, cy in [(x1,y1),(x2,y1),(x2,y2),(x1,y2)]:
                    cv2.circle(frame, (cx, cy),
                               Config.BLUR_HANDLE_RADIUS,
                               Config.COLORS['blur_handle'], -1)
                    cv2.circle(frame, (cx, cy),
                               Config.BLUR_HANDLE_RADIUS,
                               Config.COLORS['blur_box'], _s(1))
        return frame

    @staticmethod
    def draw_crosshair(frame: np.ndarray, point: Point) -> None:
        L = _s(10)
        cv2.line(frame, (point.x - L, point.y), (point.x + L, point.y),
                 Config.COLORS['cursor'], _s(1))
        cv2.line(frame, (point.x, point.y - L), (point.x, point.y + L),
                 Config.COLORS['cursor'], _s(1))

    @staticmethod
    def draw_stats(frame: np.ndarray, state: AppState) -> None:
        cv2.putText(frame, "-- ROOM ENTRIES --",
                    (_s(10), _s(395)), cv2.FONT_HERSHEY_SIMPLEX, _fs(0.5), (200, 200, 200), _s(1))
        cv2.putText(frame, f"Glove Only: {state.room_glove}",
                    (_s(10), _s(415)), cv2.FONT_HERSHEY_SIMPLEX, _fs(0.6), (255, 255, 0), _s(2))
        cv2.putText(frame, f"Gown Only:  {state.room_gown}",
                    (_s(10), _s(440)), cv2.FONT_HERSHEY_SIMPLEX, _fs(0.6), (0, 255, 255), _s(2))
        cv2.putText(frame, f"Both:       {state.room_both}",
                    (_s(10), _s(465)), cv2.FONT_HERSHEY_SIMPLEX, _fs(0.6), (0, 255, 0), _s(2))
        cv2.putText(frame, f"No PPE:     {state.room_none}",
                    (_s(10), _s(490)), cv2.FONT_HERSHEY_SIMPLEX, _fs(0.6), (0, 0, 255), _s(2))

        cv2.putText(frame, "-- RED ZONE ENTRIES --",
                    (_s(490), _s(395)), cv2.FONT_HERSHEY_SIMPLEX, _fs(0.5), (200, 200, 200), _s(1))
        cv2.putText(frame, f"Glove Only: {state.zone_glove}",
                    (_s(490), _s(415)), cv2.FONT_HERSHEY_SIMPLEX, _fs(0.6), (255, 255, 0), _s(2))
        cv2.putText(frame, f"Gown Only:  {state.zone_gown}",
                    (_s(490), _s(440)), cv2.FONT_HERSHEY_SIMPLEX, _fs(0.6), (0, 255, 255), _s(2))
        cv2.putText(frame, f"Both:       {state.zone_both}",
                    (_s(490), _s(465)), cv2.FONT_HERSHEY_SIMPLEX, _fs(0.6), (0, 255, 0), _s(2))
        cv2.putText(frame, f"No PPE:     {state.zone_none}",
                    (_s(490), _s(490)), cv2.FONT_HERSHEY_SIMPLEX, _fs(0.6), (0, 0, 255), _s(2))


class CameraStream:

    def __init__(self, camera_index: int):
        self.cap = None
        if sys.platform.startswith("win"):
            self.cap = cv2.VideoCapture(camera_index, cv2.CAP_DSHOW)
            if not self.cap.isOpened():
                self.cap.release()
                self.cap = None
        if self.cap is None:
            self.cap = cv2.VideoCapture(camera_index)

        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, Config.CAPTURE_WIDTH)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, Config.CAPTURE_HEIGHT)
        time.sleep(0.3)

        self._lock = threading.Lock()
        self._frame = None
        self._native_size = None
        self._ret = False
        self._running = False
        self._thread = None

    def isOpened(self) -> bool:
        return self.cap.isOpened()

    @property
    def frame_size(self) -> Tuple[int, int]:
        with self._lock:
            if self._native_size is None:
                return (Config.CAPTURE_WIDTH, Config.CAPTURE_HEIGHT)
            return self._native_size

    def start(self, timeout: float = 2.0) -> "CameraStream":
        self._running = True
        self._thread = threading.Thread(target=self._update, daemon=True)
        self._thread.start()
        deadline = time.time() + timeout
        while time.time() < deadline:
            with self._lock:
                if self._frame is not None:
                    break
            time.sleep(0.01)
        return self

    def _update(self):
        consecutive_failures = 0
        while self._running:
            ret, frame = self.cap.read()
            if ret and frame is not None:
                consecutive_failures = 0
                native_size = (frame.shape[1], frame.shape[0])
                if (frame.shape[1], frame.shape[0]) != (Config.FRAME_WIDTH,
                                                        Config.FRAME_HEIGHT):
                    frame = cv2.resize(frame, (Config.FRAME_WIDTH,
                                               Config.FRAME_HEIGHT))
                with self._lock:
                    self._ret = True
                    self._frame = frame
                    self._native_size = native_size
                continue

            consecutive_failures += 1
            if consecutive_failures >= Config.CAMERA_MAX_CONSECUTIVE_FAILURES:
                with self._lock:
                    self._ret = False
                break
            time.sleep(Config.CAMERA_RETRY_DELAY)

    def read(self):
        with self._lock:
            ret, frame = self._ret, self._frame
        return ret, (None if frame is None else frame.copy())

    def release(self):
        self._running = False
        if self._thread is not None:
            self._thread.join(timeout=1.0)
        self.cap.release()


class FrameEntryPPEDetector:
    def __init__(self):
        self.state      = AppState()
        self.detector   = PPEDetector()
        self.face_blur  = FaceBlurDetector()
        self.tracker    = ZoneTracker()
        self.visualizer = Visualizer()
        self.capture_resolution = (Config.FRAME_WIDTH, Config.FRAME_HEIGHT)
        os.makedirs(Config.OUTPUT_FOLDER, exist_ok=True)
        self._load_polygon()

    def _load_polygon(self):
        if os.path.exists(Config.POLYGON_FILE):
            try:
                with open(Config.POLYGON_FILE, "r") as f:
                    data = json.load(f)
                if isinstance(data, dict):
                    src_w, src_h = data.get("frame_size",
                                            (Config.FRAME_WIDTH, Config.FRAME_HEIGHT))
                    pts = data["points"]
                else:
                    src_w, src_h = Config.LEGACY_FRAME_WIDTH, Config.LEGACY_FRAME_HEIGHT
                    pts = data
                sx = Config.FRAME_WIDTH / src_w
                sy = Config.FRAME_HEIGHT / src_h
                self.state.polygon_points = [Point(int(round(p[0] * sx)),
                                                   int(round(p[1] * sy)))
                                             for p in pts]
            except Exception:
                pass

    def _save_polygon(self):
        if len(self.state.polygon_points) == 4:
            try:
                with open(Config.POLYGON_FILE, "w") as f:
                    json.dump({
                        "frame_size": [Config.FRAME_WIDTH, Config.FRAME_HEIGHT],
                        "points": [p.as_tuple() for p in self.state.polygon_points],
                    }, f)
            except Exception:
                pass

    def _clear_polygon(self):
        self.state.polygon_points = []
        if os.path.exists(Config.POLYGON_FILE):
            try:
                os.remove(Config.POLYGON_FILE)
            except Exception:
                pass
        for pid in self.state.person_trackers:
            self.state.person_trackers[pid]["in_zone"] = False
            self.state.person_trackers[pid]["zone_history"] = []
            self.state.person_trackers[pid]["zone_confirmed"] = None


    def _hit_corner(self, box, x, y):
        x1, y1, x2, y2 = box
        r = Config.BLUR_HANDLE_HIT
        for i, (cx, cy) in enumerate([(x1,y1),(x2,y1),(x2,y2),(x1,y2)]):
            if abs(x - cx) <= r and abs(y - cy) <= r:
                return i
        return -1

    def _hit_box(self, box, x, y):
        x1, y1, x2, y2 = box
        return x1 < x < x2 and y1 < y < y2

    @staticmethod
    def _point_in_rect(x: int, y: int, rx: int, ry: int, w: int, h: int) -> bool:
        return rx <= x <= rx + w and ry <= y <= ry + h

    def _apply_corner_drag(self, box, corner, x, y):
        x1, y1, x2, y2 = box
        if corner == 0:   x1, y1 = x, y
        elif corner == 1: x2, y1 = x, y
        elif corner == 2: x2, y2 = x, y
        elif corner == 3: x1, y2 = x, y
        m = _s(20)
        x1, x2 = (min(x1,x2-m), max(x1+m,x2)) if x1 >= x2 else (x1, max(x1+m,x2))
        y1, y2 = (min(y1,y2-m), max(y1+m,y2)) if y1 >= y2 else (y1, max(y1+m,y2))
        return [x1, y1, x2, y2]


    def _mouse_callback(self, event, x, y, flags, param):
        self.state.cursor_pos = Point(x, y)
        s = self.state

        if event == cv2.EVENT_MOUSEMOVE:
            if s.blur_drag_state == "drawing":
                sx, sy = s.blur_draw_start
                if s.manual_blur_boxes:
                    s.manual_blur_boxes[-1] = [min(sx,x), min(sy,y),
                                                max(sx,x), max(sy,y)]
            elif s.blur_drag_state == "resizing" and s.blur_drag_box_idx >= 0:
                s.manual_blur_boxes[s.blur_drag_box_idx] = self._apply_corner_drag(
                    s.manual_blur_boxes[s.blur_drag_box_idx],
                    s.blur_drag_corner, x, y
                )
            elif s.blur_drag_state == "dragging" and s.blur_drag_box_idx >= 0:
                ox, oy = s.blur_drag_offset
                box = s.manual_blur_boxes[s.blur_drag_box_idx]
                bw  = box[2] - box[0]
                bh  = box[3] - box[1]
                nx1 = x - ox
                ny1 = y - oy
                s.manual_blur_boxes[s.blur_drag_box_idx] = [nx1, ny1, nx1+bw, ny1+bh]
            return

        if event == cv2.EVENT_LBUTTONDOWN:
            rp = Config.RECORD_BUTTON_POS
            bs = Config.BUTTON_SIZE

            if self._point_in_rect(x, y, rp.x, rp.y, bs[0], bs[1]):
                self._toggle_recording()
                return

            rsp = Config.RESET_BUTTON_POS
            if self._point_in_rect(x, y, rsp.x, rsp.y, bs[0], bs[1]):
                self._reset_state()
                return

            if len(s.polygon_points) > 0:
                cp = Config.CLEAR_ZONE_BUTTON_POS
                if self._point_in_rect(x, y, cp.x, cp.y, bs[0], bs[1]):
                    self._clear_polygon()
                    return

            bp = Config.BLUR_BUTTON_POS
            if self._point_in_rect(x, y, bp.x, bp.y, bs[0], bs[1]):
                s.manual_blur_mode = not s.manual_blur_mode
                s.blur_drag_state  = "idle"
                return

            if s.manual_blur_mode:
                for idx, box in enumerate(s.manual_blur_boxes):
                    corner = self._hit_corner(box, x, y)
                    if corner >= 0:
                        s.blur_drag_state    = "resizing"
                        s.blur_drag_box_idx  = idx
                        s.blur_drag_corner   = corner
                        return

                for idx, box in enumerate(s.manual_blur_boxes):
                    if self._hit_box(box, x, y):
                        s.blur_drag_state   = "dragging"
                        s.blur_drag_box_idx = idx
                        s.blur_drag_offset  = (x - box[0], y - box[1])
                        return

                s.blur_draw_start = (x, y)
                s.manual_blur_boxes.append([x, y, x+1, y+1])
                s.blur_drag_state = "drawing"
                return

            if len(s.polygon_points) < 4:
                s.polygon_points.append(Point(x, y))
                if len(s.polygon_points) == 4:
                    self._save_polygon()

        if event == cv2.EVENT_LBUTTONUP:
            if s.blur_drag_state == "drawing":
                if s.manual_blur_boxes:
                    box = s.manual_blur_boxes[-1]
                    if (box[2] - box[0]) < _s(10) or (box[3] - box[1]) < _s(10):
                        s.manual_blur_boxes.pop()
            s.blur_drag_state   = "idle"
            s.blur_drag_box_idx = -1
            s.blur_drag_corner  = -1

        if event == cv2.EVENT_RBUTTONDOWN and s.manual_blur_mode:
            for idx, box in enumerate(s.manual_blur_boxes):
                if self._hit_box(box, x, y) or self._hit_corner(box, x, y) >= 0:
                    s.manual_blur_boxes.pop(idx)
                    return

    def _toggle_recording(self):
        self.state.recording = not self.state.recording
        if self.state.recording:
            timestamp = datetime.now().strftime('%Y-%m-%d_%H-%M-%S')
            rec_w, rec_h = self.capture_resolution

            avi_path = os.path.join(Config.OUTPUT_FOLDER,
                                    f"recording_{timestamp}.avi")
            raw_avi_path = os.path.join(Config.OUTPUT_FOLDER,
                                        f"raw_{timestamp}.avi")
            try:
                self.state.video_writer = cv2.VideoWriter(
                    avi_path, cv2.VideoWriter_fourcc(*"XVID"),
                    Config.RECORD_FPS, (rec_w, rec_h)
                )
                self.state.raw_video_writer = cv2.VideoWriter(
                    raw_avi_path, cv2.VideoWriter_fourcc(*"XVID"),
                    Config.RECORD_FPS, (rec_w, rec_h)
                )
                self.state.record_start_time = time.time()
                self.state.record_frames_written = 0
            except Exception:
                if self.state.video_writer:
                    self.state.video_writer.release()
                    self.state.video_writer = None
                if self.state.raw_video_writer:
                    self.state.raw_video_writer.release()
                    self.state.raw_video_writer = None
                self.state.recording = False
                return


            try:
                csv_path = os.path.join(
                    Config.OUTPUT_FOLDER, f"log_{timestamp}.csv"
                )
                csv_file = open(csv_path, mode="w", newline="")
                csv_writer = csv.writer(csv_file)

                csv_writer.writerow(["Time", "Type", "Gloves (0/1)", "Gown (0/1)"])

                self.state.csv_file = csv_file
                self.state.csv_writer = csv_writer
                self.state.csv_path = csv_path

            except Exception:
                pass
        else:
            if self.state.video_writer:
                self.state.video_writer.release()
                self.state.video_writer = None
            if self.state.raw_video_writer:
                self.state.raw_video_writer.release()
                self.state.raw_video_writer = None

            if self.state.csv_file:
                try:
                    self.state.csv_file.close()
                except Exception:
                    pass
                self.state.csv_file = None
                self.state.csv_writer = None

    def _reset_state(self):
        self.state.person_trackers = {}
        self.state.room_glove = self.state.room_gown = 0
        self.state.room_both  = self.state.room_none = 0
        self.state.zone_glove = self.state.zone_gown = 0
        self.state.zone_both  = self.state.zone_none = 0

    def _resolve_person_id(self, person: Person, used_ids: set) -> int:
        person_id = person.track_id
        if person_id < 0 or person_id in used_ids:
            existing_max = max(self.state.person_trackers.keys(), default=-1)
            used_max     = max(used_ids, default=-1)
            person_id    = max(existing_max, used_max) + 1
        used_ids.add(person_id)
        return person_id

    def _face_already_blurred(self, person_bbox: BoundingBox,
                              face_boxes: List[BoundingBox]) -> bool:
        for fb in face_boxes:
            fcx = (fb.x1 + fb.x2) // 2
            fcy = (fb.y1 + fb.y2) // 2
            if self._point_in_rect(fcx, fcy, person_bbox.x1, person_bbox.y1,
                                   person_bbox.width, person_bbox.height):
                return True
        return False

    def _default_tracker(self) -> Dict:
        return {
            "frames_outside":      0,
            "near_edge":           False,
            "edge_seen":           False,
            "presence_history":    [],
            "presence_confirmed":  False,
            "in_zone":               False,
            "zone_history":           [],
            "zone_confirmed":         None,
            "room_ppe_tally":          [],
            "room_ppe_locked_status":  None,
            "pending_room_entry":      False,
            "zone_ppe_tally":          [],
            "zone_ppe_locked_status":  None,
            "pending_zone_entry":      False,
        }


    def _append_csv_row(self, encounter_type: str, has_glove: bool, has_gown: bool):
        if not self.state.recording or self.state.csv_writer is None:
            return
        try:
            entry_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            self.state.csv_writer.writerow([
                entry_time,
                encounter_type,
                int(has_glove),
                int(has_gown)
            ])
        except Exception:
            pass

    def _record_entry(self, prefix: str, csv_tag: str, has_glove: bool, has_gown: bool):
        entry_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        if has_glove and has_gown:
            suffix, etype = "both", "GLOVE + GOWN"
        elif has_glove:
            suffix, etype = "glove", "GLOVE ONLY"
        elif has_gown:
            suffix, etype = "gown", "GOWN ONLY"
        else:
            suffix, etype = "none", "NO PPE"
        attr = f"{prefix}_{suffix}"
        setattr(self.state, attr, getattr(self.state, attr) + 1)
        print(f"{prefix.upper()} ENTRY  {entry_time} | {etype}")
        self._append_csv_row(csv_tag, has_glove, has_gown)


    def _process_frame(self, frame: np.ndarray) -> np.ndarray:
        raw_frame = frame
        if (frame.shape[1], frame.shape[0]) != (Config.FRAME_WIDTH, Config.FRAME_HEIGHT):
            raw_frame = frame = cv2.resize(frame, (Config.FRAME_WIDTH,
                                                   Config.FRAME_HEIGHT))
        frame = raw_frame.copy()
        frame_h, frame_w = frame.shape[:2]

        cv2.putText(frame, datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    (_s(460), _s(530)), cv2.FONT_HERSHEY_SIMPLEX, _fs(0.6),
                    (255, 255, 255), _s(2))

        self.visualizer.draw_crosshair(frame, self.state.cursor_pos)
        self.visualizer.draw_buttons(frame, self.state)

        frame = self.visualizer.draw_manual_blur_boxes(frame, self.state)

        self.visualizer.draw_polygon(frame, self.state.polygon_points)

        people = self.detector.detect_people(frame)

        frame, blurred_face_boxes = self.face_blur.blur_faces(frame)

        pad = _s(20)
        rois = []
        for person in people:
            x1, y1, x2, y2 = person.bbox.as_tuple()
            rois.append((max(0, x1-pad), max(0, y1-pad),
                         min(frame_w, x2+pad), min(frame_h, y2+pad)))

        person_ppe_map = self.detector.detect_ppe_batch(frame, rois)
        ppe_boxes = [item for sublist in person_ppe_map for item in sublist]

        for ppe_box, cls in ppe_boxes:
            cv2.rectangle(frame, (ppe_box.x1, ppe_box.y1),
                          (ppe_box.x2, ppe_box.y2),
                          Config.COLORS['ppe_detection'], _s(2))
            cv2.putText(frame, cls, (ppe_box.x1, ppe_box.y1 - _s(5)),
                        cv2.FONT_HERSHEY_SIMPLEX, _fs(0.5),
                        Config.COLORS['ppe_detection'], _s(2))

        new_trackers = {}
        used_ids = set()

        poly_np = (ZoneTracker.polygon_as_np(self.state.polygon_points)
                   if len(self.state.polygon_points) == 4 else None)

        for idx, person in enumerate(people):
            if not self._face_already_blurred(person.bbox, blurred_face_boxes):
                frame = self.visualizer.blur_head(frame, person.landmarks)
            frame = self.visualizer.draw_skeleton(frame, person.landmarks)

            person_id  = self._resolve_person_id(person, used_ids)
            prev       = self.state.person_trackers.get(person_id,
                                                         self._default_tracker())

            has_glove, has_gown = self.tracker.person_ppe_type(
                person.bbox, person.landmarks, person_ppe_map[idx]
            )

            edge_distance = self.tracker.edge_signed_distance(
                person.bbox, frame_w, frame_h
            )
            near_edge = self.tracker.resolve_hysteresis_state(
                prev.get("near_edge", False), edge_distance, Config.ROOM_HYSTERESIS_MARGIN
            )
            was_near_edge_this_arrival = prev.get("edge_seen", False) or near_edge
            edge_seen = was_near_edge_this_arrival

            presence_history = prev.get("presence_history", [])
            presence_confirmed = ZoneTracker.rolling_vote(
                presence_history, True,
                Config.ROOM_CONFIRM_WINDOW, Config.ROOM_CONFIRM_RATIO,
                prev.get("presence_confirmed")
            )

            pending_room_entry = prev.get("pending_room_entry", False)
            if (presence_confirmed is True
                    and prev.get("presence_confirmed") is False
                    and was_near_edge_this_arrival):
                pending_room_entry = True
                edge_seen = False

            room_ppe_tally = prev.get("room_ppe_tally", [])
            room_ppe_locked_status = prev.get("room_ppe_locked_status")
            if was_near_edge_this_arrival:
                room_ppe_locked_status = ZoneTracker.tally_category(
                    room_ppe_tally, (has_glove, has_gown),
                    Config.PPE_TALLY_FRAMES, Config.PPE_TALLY_THRESHOLD,
                    (False, False), room_ppe_locked_status
                )
            if pending_room_entry and room_ppe_locked_status is not None:
                self._record_entry("room", "R", *room_ppe_locked_status)
                pending_room_entry = False
                room_ppe_tally = []
                room_ppe_locked_status = None

            zone_distance = self.tracker.zone_signed_distance(person.landmarks, poly_np)
            in_zone = self.tracker.resolve_hysteresis_state(
                prev["in_zone"], zone_distance, Config.ZONE_HYSTERESIS_MARGIN
            )

            zone_history = prev.get("zone_history", [])
            zone_confirmed = ZoneTracker.rolling_vote(
                zone_history, in_zone,
                Config.ZONE_CONFIRM_WINDOW, Config.ZONE_CONFIRM_RATIO,
                prev.get("zone_confirmed")
            )

            pending_zone_entry = prev.get("pending_zone_entry", False)
            if zone_confirmed is True and prev.get("zone_confirmed") is False:
                pending_zone_entry = True

            zone_ppe_tally = prev.get("zone_ppe_tally", [])
            zone_ppe_locked_status = prev.get("zone_ppe_locked_status")
            if in_zone:
                zone_ppe_locked_status = ZoneTracker.tally_category(
                    zone_ppe_tally, (has_glove, has_gown),
                    Config.PPE_TALLY_FRAMES, Config.PPE_TALLY_THRESHOLD,
                    (False, False), zone_ppe_locked_status
                )
            if pending_zone_entry and zone_ppe_locked_status is not None:
                self._record_entry("zone", "Z", *zone_ppe_locked_status)
                pending_zone_entry = False
                zone_ppe_tally = []
                zone_ppe_locked_status = None

            new_trackers[person_id] = {
                "frames_outside":      0,
                "near_edge":           near_edge,
                "edge_seen":           edge_seen,
                "presence_history":    presence_history,
                "presence_confirmed":  presence_confirmed,
                "in_zone":               in_zone,
                "zone_history":           zone_history,
                "zone_confirmed":         zone_confirmed,
                "room_ppe_tally":          room_ppe_tally,
                "room_ppe_locked_status":  room_ppe_locked_status,
                "pending_room_entry":      pending_room_entry,
                "zone_ppe_tally":          zone_ppe_tally,
                "zone_ppe_locked_status":  zone_ppe_locked_status,
                "pending_zone_entry":      pending_zone_entry,
            }

            if has_glove and has_gown:
                color = (0, 255, 0);   status = "GLOVE + GOWN"
            elif has_glove:
                color = (255, 255, 0); status = "GLOVE"
            elif has_gown:
                color = (0, 255, 255); status = "GOWN"
            else:
                color = (0, 0, 255);   status = "NO PPE"

            cv2.rectangle(frame,
                          (person.bbox.x1, person.bbox.y1),
                          (person.bbox.x2, person.bbox.y2), color, _s(2))
            cv2.putText(frame, status,
                        (person.bbox.x1, person.bbox.y1 - _s(10)),
                        cv2.FONT_HERSHEY_SIMPLEX, _fs(0.5), color, _s(2))

        for pid, t in self.state.person_trackers.items():
            if pid in new_trackers:
                continue

            room_fo = t["frames_outside"] + 1

            presence_history = t.get("presence_history", [])
            presence_confirmed = ZoneTracker.rolling_vote(
                presence_history, False,
                Config.ROOM_CONFIRM_WINDOW, Config.ROOM_CONFIRM_RATIO,
                t.get("presence_confirmed")
            )

            if room_fo > Config.TRACKER_PRUNE_FRAMES:
                continue

            new_trackers[pid] = {
                "frames_outside":      room_fo,
                "near_edge":           t.get("near_edge", False),
                "edge_seen":           t.get("edge_seen", False),
                "presence_history":    presence_history,
                "presence_confirmed":  presence_confirmed,
                "in_zone":               False,
                "zone_history":           t.get("zone_history", []),
                "zone_confirmed":         t.get("zone_confirmed"),
                "room_ppe_tally":          t.get("room_ppe_tally", []),
                "room_ppe_locked_status":  t.get("room_ppe_locked_status"),
                "pending_room_entry":      t.get("pending_room_entry", False),
                "zone_ppe_tally":          t.get("zone_ppe_tally", []),
                "zone_ppe_locked_status":  t.get("zone_ppe_locked_status"),
                "pending_zone_entry":      t.get("pending_zone_entry", False),
            }

        self.state.person_trackers = new_trackers
        self.visualizer.draw_stats(frame, self.state)

        if self.state.recording and self.state.video_writer:
            elapsed = time.time() - self.state.record_start_time
            target_frame_index = int(elapsed * Config.RECORD_FPS)
            catchup = 0

            rec_w, rec_h = self.capture_resolution
            annotated_out = (frame if (frame_w, frame_h) == (rec_w, rec_h)
                              else cv2.resize(frame, (rec_w, rec_h)))
            raw_h, raw_w = raw_frame.shape[:2]
            raw_out = (raw_frame if (raw_w, raw_h) == (rec_w, rec_h)
                        else cv2.resize(raw_frame, (rec_w, rec_h)))

            while (self.state.record_frames_written <= target_frame_index
                    and catchup < Config.RECORD_MAX_CATCHUP):
                self.state.video_writer.write(annotated_out)
                if self.state.raw_video_writer:
                    self.state.raw_video_writer.write(raw_out)
                self.state.record_frames_written += 1
                catchup += 1

        return frame


    def run(self, camera_index: int = 1):
        cap = CameraStream(camera_index)
        if not cap.isOpened():
            return
        cap.start()
        self.capture_resolution = (Config.FRAME_WIDTH, Config.FRAME_HEIGHT)

        cv2.namedWindow("PPE Detection", cv2.WINDOW_NORMAL)
        cv2.resizeWindow("PPE Detection", Config.FRAME_WIDTH, Config.FRAME_HEIGHT)
        cv2.setMouseCallback("PPE Detection", self._mouse_callback)

        try:
            while True:
                ret, frame = cap.read()
                if not ret or frame is None:
                    break
                cv2.imshow("PPE Detection", self._process_frame(frame))
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
        except KeyboardInterrupt:
            pass
        finally:
            cap.release()
            if self.state.video_writer:
                self.state.video_writer.release()
            cv2.destroyAllWindows()


if __name__ == "__main__":
    app = FrameEntryPPEDetector()
    app.run(camera_index=1)

#!/usr/bin/env python3
"""
Height Estimator Prototype (Webcam + MediaPipe Pose) — with iPhone reference calibration

Yes — using your iPhone 13 as a known-size reference can significantly improve accuracy, because it
provides an absolute scale (meters per pixel) that a monocular webcam cannot infer on its own.

Scaling modes
-------------
1) Phone Reference (recommended): Press 'c', hold iPhone vertically in frame, and click TOP then BOTTOM.
2) Anthropometric fallback: If you never calibrate, it estimates scale from assumed shoulder width.

iPhone 13 height
----------------
iPhone 13 height is 5.78 in ≈ 146.7 mm = 0.1467 m.

Critical accuracy notes
-----------------------
- The phone must be at the same distance to camera as your body (same plane). Best: hold it flat against
  your torso. Do NOT extend it toward the camera.
- After calibrating, avoid stepping forward/back. If you change distance, recalibrate.
- Full body should be visible for head-to-feet height.

Controls
--------
- c = calibrate using phone reference (click top then bottom)
- r = reset calibration (fallback to shoulder-based scale)
- q = quit
"""

from __future__ import annotations

import math
import os
import platform
import time
import urllib.request
from dataclasses import dataclass
from typing import Dict, Optional, Tuple, List

import cv2

import mediapipe as mp
import json, os

CALIB_FILE = "calibration.json"
IPHONE_13_HEIGHT_M = 0.1467
ASSUMED_SHOULDER_WIDTH_M = 0.35
VISIBILITY_THRESHOLD = 0.55
SMOOTHING_ALPHA = 0.20
MIN_SHOULDER_PX = 60
MAX_REASONABLE_HEIGHT_M = 2.30
MIN_REASONABLE_HEIGHT_M = 1.20

POSE_TASK_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task"
)
POSE_TASK_MODEL_FILENAME = "pose_landmarker_lite.task"


@dataclass
class Point:
    x: int
    y: int


def l2(a: Point, b: Point) -> float:
    return math.hypot(a.x - b.x, a.y - b.y)


def draw_text(img, text: str, org: Tuple[int, int], scale: float = 0.7, thickness: int = 2):
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thickness + 2, cv2.LINE_AA)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), thickness, cv2.LINE_AA)


def open_webcam(index: int = 0) -> cv2.VideoCapture:
    sysname = platform.system().lower()
    if "windows" in sysname:
        cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
        if cap.isOpened():
            return cap
    return cv2.VideoCapture(index)


def choose_top_y(lms: Dict[str, Tuple[Point, float]]) -> Optional[int]:
    head_keys = ["NOSE", "LEFT_EYE", "RIGHT_EYE", "LEFT_EAR", "RIGHT_EAR"]
    candidates = [(pt.y, vis) for k, (pt, vis) in lms.items() if k in head_keys and vis >= VISIBILITY_THRESHOLD]
    if not candidates:
        return None
    return min(y for y, _ in candidates)


def choose_bottom_y(lms: Dict[str, Tuple[Point, float]]) -> Optional[int]:
    bottom_priority = [
        "LEFT_HEEL", "RIGHT_HEEL",
        "LEFT_FOOT_INDEX", "RIGHT_FOOT_INDEX",
        "LEFT_ANKLE", "RIGHT_ANKLE",
    ]
    candidates: List[int] = []
    for k in bottom_priority:
        if k in lms:
            pt, vis = lms[k]
            if vis >= VISIBILITY_THRESHOLD:
                candidates.append(pt.y)
    if candidates:
        return max(candidates)
    return None


# -------- MediaPipe backends --------

def _solutions_available() -> bool:
    return hasattr(mp, "solutions") and hasattr(mp.solutions, "pose")


def _solutions_landmarks(results, w: int, h: int) -> Optional[Dict[str, Tuple[Point, float]]]:
    if not results.pose_landmarks:
        return None

    pose = mp.solutions.pose
    keys = [
        "NOSE", "LEFT_EYE", "RIGHT_EYE", "LEFT_EAR", "RIGHT_EAR",
        "LEFT_SHOULDER", "RIGHT_SHOULDER",
        "LEFT_ANKLE", "RIGHT_ANKLE",
        "LEFT_HEEL", "RIGHT_HEEL",
        "LEFT_FOOT_INDEX", "RIGHT_FOOT_INDEX",
    ]

    out: Dict[str, Tuple[Point, float]] = {}
    for k in keys:
        idx = pose.PoseLandmark[k].value
        lm = results.pose_landmarks.landmark[idx]
        pt = Point(int(lm.x * w), int(lm.y * h))
        vis = float(getattr(lm, "visibility", 0.0))
        out[k] = (pt, vis)
    return out


TASK_LM_INDEX = {
    "NOSE": 0,
    "LEFT_EYE": 2,
    "RIGHT_EYE": 5,
    "LEFT_EAR": 7,
    "RIGHT_EAR": 8,
    "LEFT_SHOULDER": 11,
    "RIGHT_SHOULDER": 12,
    "LEFT_ANKLE": 27,
    "RIGHT_ANKLE": 28,
    "LEFT_HEEL": 29,
    "RIGHT_HEEL": 30,
    "LEFT_FOOT_INDEX": 31,
    "RIGHT_FOOT_INDEX": 32,
}

TASK_LM_INDEX_DRAW_ONLY = {
    "LEFT_ELBOW": 13,
    "RIGHT_ELBOW": 14,
    "LEFT_WRIST": 15,
    "RIGHT_WRIST": 16,
    "LEFT_HIP": 23,
    "RIGHT_HIP": 24,
    "LEFT_KNEE": 25,
    "RIGHT_KNEE": 26,
}

TASK_LM_INDEX_ALL = dict(TASK_LM_INDEX)
TASK_LM_INDEX_ALL.update(TASK_LM_INDEX_DRAW_ONLY)

TASK_CONNECTIONS = [
    ("LEFT_SHOULDER", "RIGHT_SHOULDER"),
    ("LEFT_SHOULDER", "LEFT_ELBOW"),
    ("LEFT_ELBOW", "LEFT_WRIST"),
    ("RIGHT_SHOULDER", "RIGHT_ELBOW"),
    ("RIGHT_ELBOW", "RIGHT_WRIST"),
    ("LEFT_SHOULDER", "LEFT_HIP"),
    ("RIGHT_SHOULDER", "RIGHT_HIP"),
    ("LEFT_HIP", "RIGHT_HIP"),
    ("LEFT_HIP", "LEFT_KNEE"),
    ("LEFT_KNEE", "LEFT_ANKLE"),
    ("RIGHT_HIP", "RIGHT_KNEE"),
    ("RIGHT_KNEE", "RIGHT_ANKLE"),
]


def ensure_pose_task_model(model_dir: str) -> str:
    os.makedirs(model_dir, exist_ok=True)
    model_path = os.path.join(model_dir, POSE_TASK_MODEL_FILENAME)
    if os.path.exists(model_path) and os.path.getsize(model_path) > 1024:
        return model_path
    print(f"Downloading MediaPipe pose model to: {model_path}")
    urllib.request.urlretrieve(POSE_TASK_MODEL_URL, model_path)
    return model_path


def draw_task_landmarks(frame, landmarks, w: int, h: int):
    for lm in landmarks:
        x, y = int(lm.x * w), int(lm.y * h)
        cv2.circle(frame, (x, y), 3, (255, 255, 255), -1)

    for a, b in TASK_CONNECTIONS:
        if a not in TASK_LM_INDEX_ALL or b not in TASK_LM_INDEX_ALL:
            continue
        ia, ib = TASK_LM_INDEX_ALL[a], TASK_LM_INDEX_ALL[b]
        la, lb = landmarks[ia], landmarks[ib]
        xa, ya = int(la.x * w), int(la.y * h)
        xb, yb = int(lb.x * w), int(lb.y * h)
        cv2.line(frame, (xa, ya), (xb, yb), (255, 255, 255), 2)


def _tasks_landmarks(pose_result, w: int, h: int) -> Optional[Dict[str, Tuple[Point, float]]]:
    if not pose_result.pose_landmarks:
        return None
    lms0 = pose_result.pose_landmarks[0]
    out: Dict[str, Tuple[Point, float]] = {}
    for name, idx in TASK_LM_INDEX.items():
        lm = lms0[idx]
        pt = Point(int(lm.x * w), int(lm.y * h))
        vis = float(getattr(lm, "visibility", 0.0))
        out[name] = (pt, vis)
    return out


# -------- Phone calibration --------

class ClickCalibrator:
    def __init__(self):
        self.points: List[Tuple[int, int]] = []
        self.done = False

    def on_mouse(self, event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN and not self.done:
            self.points.append((x, y))
            if len(self.points) >= 2:
                self.done = True

    def phone_px_height(self) -> Optional[float]:
        if len(self.points) < 2:
            return None
        (_, y1), (_, y2) = self.points[0], self.points[1]
        return float(abs(y2 - y1))


# -------- Height + scale --------

def estimate_height_px(lms: Dict[str, Tuple[Point, float]]) -> Tuple[Optional[float], List[str]]:
    status: List[str] = []
    top_y = choose_top_y(lms)
    bottom_y = choose_bottom_y(lms)

    if top_y is None:
        status.append("Need head visible.")
    if bottom_y is None:
        status.append("Need feet visible (heels/feet/ankles).")
    if top_y is None or bottom_y is None or bottom_y <= top_y:
        return None, status
    return float(bottom_y - top_y), status


def estimate_scale_m_per_px_from_shoulders(lms: Dict[str, Tuple[Point, float]]) -> Tuple[Optional[float], List[str]]:
    status: List[str] = []
    (ls_pt, ls_vis) = lms.get("LEFT_SHOULDER", (None, 0.0))
    (rs_pt, rs_vis) = lms.get("RIGHT_SHOULDER", (None, 0.0))

    if ls_pt is None or rs_pt is None or ls_vis < VISIBILITY_THRESHOLD or rs_vis < VISIBILITY_THRESHOLD:
        status.append("Need clear shoulders for fallback scale.")
        return None, status

    shoulder_px = l2(ls_pt, rs_pt)
    if shoulder_px < MIN_SHOULDER_PX:
        status.append("Move closer (shoulders too small).")
        return None, status

    return ASSUMED_SHOULDER_WIDTH_M / shoulder_px, status


def main() -> int:
    cap = open_webcam(0)
    if not cap.isOpened():
        print("ERROR: Could not open webcam.")
        return 1

    using_solutions = _solutions_available()

    pose_solution = None
    task_landmarker = None

    if using_solutions:
        mp_pose = mp.solutions.pose
        mp_drawing = mp.solutions.drawing_utils
        mp_styles = mp.solutions.drawing_styles
        pose_solution = mp_pose.Pose(
            static_image_mode=False,
            model_complexity=2,
            smooth_landmarks=True,
            enable_segmentation=False,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        print("Backend: MediaPipe Solutions (legacy)")
    else:
        try:
            BaseOptions = mp.tasks.BaseOptions
            PoseLandmarker = mp.tasks.vision.PoseLandmarker
            PoseLandmarkerOptions = mp.tasks.vision.PoseLandmarkerOptions
            RunningMode = mp.tasks.vision.RunningMode
        except Exception as e:
            print("ERROR: MediaPipe Tasks API not available:", e)
            return 2

        script_dir = os.path.dirname(os.path.abspath(__file__))
        model_path = ensure_pose_task_model(script_dir)
        options = PoseLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=model_path),
            running_mode=RunningMode.VIDEO,
            num_poses=1,
            min_pose_detection_confidence=0.5,
            min_pose_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        task_landmarker = PoseLandmarker.create_from_options(options)
        print("Backend: MediaPipe Tasks (PoseLandmarker)")

    meters_per_px_calibrated: Optional[float] = None
    height_ema: Optional[float] = None
    frame_ts_ms = 0
    last_time = time.time()

    while True:
        ok, frame = cap.read()
        if not ok or frame is None:
            print("ERROR: Failed to read webcam frame.")
            break

        frame = cv2.flip(frame, 1)
        h, w = frame.shape[:2]
        status_lines: List[str] = []
        lms = None

        if using_solutions and pose_solution is not None:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            rgb.flags.writeable = False
            results = pose_solution.process(rgb)
            rgb.flags.writeable = True
            if results.pose_landmarks:
                mp_drawing.draw_landmarks(
                    frame,
                    results.pose_landmarks,
                    mp.solutions.pose.POSE_CONNECTIONS,
                    landmark_drawing_spec=mp_styles.get_default_pose_landmarks_style(),
                )
                lms = _solutions_landmarks(results, w, h)
        else:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            now = time.time()
            dt = max(0.0, now - last_time)
            last_time = now
            frame_ts_ms += int(dt * 1000)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            pose_result = task_landmarker.detect_for_video(mp_image, frame_ts_ms)
            if pose_result.pose_landmarks:
                draw_task_landmarks(frame, pose_result.pose_landmarks[0], w, h)
                lms = _tasks_landmarks(pose_result, w, h)

        if lms is None:
            status_lines.append("No person detected. Step into view.")
        else:
            meters_per_px = meters_per_px_calibrated
            if meters_per_px is None:
                meters_per_px, st = estimate_scale_m_per_px_from_shoulders(lms)
                status_lines.extend(st)

            height_px, st2 = estimate_height_px(lms)
            status_lines.extend(st2)

            if meters_per_px is not None and height_px is not None:
                height_m = height_px * meters_per_px
                if MIN_REASONABLE_HEIGHT_M <= height_m <= MAX_REASONABLE_HEIGHT_M:
                    if height_ema is None:
                        height_ema = height_m
                    else:
                        height_ema = SMOOTHING_ALPHA * height_m + (1.0 - SMOOTHING_ALPHA) * height_ema
                else:
                    status_lines.append("Unstable estimate (recalibrate / adjust posture).")

        if height_ema is not None:
            cm = height_ema * 100.0
            inches = cm / 2.54
            feet = int(inches // 12)
            rem_in = inches - feet * 12
            draw_text(frame, f"Estimated height: {cm:.1f} cm  ({feet:d} ft {rem_in:.1f} in)", (20, 40), scale=0.8)
        else:
            draw_text(frame, "Estimated height: --", (20, 40), scale=0.8)

        if meters_per_px_calibrated is not None:
            draw_text(frame, "Scale: PHONE reference (press 'r' to reset)", (20, 70), scale=0.65)
        else:
            draw_text(frame, "Scale: shoulder prior (press 'c' to calibrate w/ phone)", (20, 70), scale=0.65)

        draw_text(frame, f"Phone prior: iPhone 13 height = {IPHONE_13_HEIGHT_M*100:.1f} cm", (20, 95), scale=0.6)
        draw_text(frame, "Controls: c=calibrate  r=reset  q=quit", (20, 120), scale=0.6)

        y0 = h - 60
        for i, line in enumerate(status_lines[:3]):
            draw_text(frame, line, (20, y0 + i * 22), scale=0.65)

        cv2.imshow("Height Estimator (Phone Reference)", frame)
        key = cv2.waitKey(1) & 0xFF

        if key == ord("q"):
            break
        if key == ord("r"):
            meters_per_px_calibrated = None
            height_ema = None
        if key == ord("c"):
            frozen = frame.copy()
            calibrator = ClickCalibrator()
            win = "CALIBRATION: click TOP then BOTTOM of phone (ESC to cancel)"
            cv2.namedWindow(win, cv2.WINDOW_NORMAL)
            cv2.setMouseCallback(win, calibrator.on_mouse)

            while True:
                vis = frozen.copy()
                draw_text(vis, "Click TOP then BOTTOM of iPhone (vertical).", (20, 40), scale=0.7)
                draw_text(vis, "Hold phone against torso (same distance).", (20, 70), scale=0.7)
                draw_text(vis, "ESC to cancel.", (20, 100), scale=0.7)

                for (x, y) in calibrator.points:
                    cv2.circle(vis, (x, y), 6, (255, 255, 255), -1)

                if calibrator.done:
                    ph = calibrator.phone_px_height()
                    if ph is not None and ph > 5:
                        meters_per_px_calibrated = IPHONE_13_HEIGHT_M / ph
                        height_ema = None
                    break

                cv2.imshow(win, vis)
                k2 = cv2.waitKey(20) & 0xFF
                if k2 == 27:
                    break

            cv2.destroyWindow(win)

    cap.release()
    cv2.destroyAllWindows()

    if task_landmarker is not None:
        try:
            task_landmarker.close()
        except Exception:
            pass
    if pose_solution is not None:
        try:
            pose_solution.close()
        except Exception:
            pass
    if height_ema is not None:
        print(f"Final estimated height: {height_ema*100:.1f} cm")
    else:
        print("No stable height estimate was produced.")

    if os.path.exists(CALIB_FILE):
        meters_per_px_calibrated = json.load(open(CALIB_FILE))["meters_per_px"]
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

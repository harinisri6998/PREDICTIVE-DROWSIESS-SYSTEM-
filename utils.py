# utils.py
import numpy as np
import json
import os
from collections import deque
from math import hypot

PROFILE_PATH = "user_profile.json"

def load_profile():
    if os.path.exists(PROFILE_PATH):
        with open(PROFILE_PATH, "r") as f:
            try:
                return json.load(f)
            except json.JSONDecodeError:
                print(f"Warning: Error decoding {PROFILE_PATH}. Creating a default profile.")
    # Create a default profile if one doesn't exist or is invalid
    data = {"user": {"offset": 0.0, "alpha": 0.001}}
    try:
        with open(PROFILE_PATH, "w") as f:
            json.dump(data, f)
    except IOError:
        print(f"Warning: Could not write default profile to {PROFILE_PATH}")
    return data

def save_profile(profile):
    try:
        with open(PROFILE_PATH, "w") as f:
            json.dump(profile, f)
    except IOError:
        print(f"Warning: Could not save profile to {PROFILE_PATH}")


# Eye Aspect Ratio (EAR)
def eye_aspect_ratio(landmarks, left_idx, right_idx):
    def ear_for_eye(idx):
        p = [landmarks[i] for i in idx]
        # Calculate vertical distances
        A = hypot(p[1][0]-p[5][0], p[1][1]-p[5][1])
        B = hypot(p[2][0]-p[4][0], p[2][1]-p[4][1])
        # Calculate horizontal distance
        C = hypot(p[0][0]-p[3][0], p[0][1]-p[3][1])
        if C == 0: # Avoid division by zero
            return 0.0
        # Calculate EAR
        return (A + B) / (2.0 * C)
    # Calculate EAR for both eyes and average them
    left_ear = ear_for_eye(left_idx)
    right_ear = ear_for_eye(right_idx)
    return (left_ear + right_ear) / 2.0

# Mouth Aspect Ratio (MAR)
def mouth_aspect_ratio(landmarks, mouth_idx):
    # Ensure landmarks list is populated and indices are valid
    if not landmarks or max(mouth_idx) >= len(landmarks):
        return 0.0

    p = [landmarks[i] for i in mouth_idx]
    # Simple vertical to horizontal ratio using approx points from MOUTH_IDX
    # Vertical distance (example: points 2 and 10 in MOUTH_IDX are usually inner upper/lower lip)
    vert_dist = hypot(p[2][0] - p[10][0], p[2][1] - p[10][1])
    # Horizontal distance (example: points 0 and 6 are usually mouth corners)
    hor_dist = hypot(p[0][0] - p[6][0], p[0][1] - p[6][1])

    if hor_dist == 0: # Avoid division by zero
        return 0.0
    # Calculate MAR
    return vert_dist / hor_dist

# Simple rolling aggregator class
class RollingWindow:
    def __init__(self, size=60):
        self.size = size
        self.deque = deque(maxlen=size) # Use deque for efficient fixed-size window

    def push(self, val):
        self.deque.append(val)

    def mean(self):
        return float(np.mean(self.deque)) if self.deque else 0.0

    def std(self):
        return float(np.std(self.deque)) if self.deque else 0.0

    def sum(self):
        return float(np.sum(self.deque)) if self.deque else 0.0

    def count_if(self, func):
        return sum(1 for v in self.deque if func(v))

    def get_values(self):
        return list(self.deque)

# Simulate telemetry data - MINIMAL VALUES FOR NORMAL DRIVING
import random, datetime
def simulate_telemetry():
    # Very low values - telemetry should barely affect the score
    steering_entropy = random.uniform(0.01, 0.10)  # Very stable steering
    speed_var = random.uniform(0.0, 0.10)  # Very stable speed
    hour = datetime.datetime.now().hour
    is_night = 1.0 if (hour < 6 or hour > 20) else 0.0
    return {"steer_entropy": steering_entropy, "speed_var": speed_var, "is_night": is_night}

# Fuse different scores into a single risk score
def fuse_scores(vision_score, telemetry_score, context_score, profile):
    # Vision score is almost everything - 95% weight
    w1, w2, w3 = 0.95, 0.03, 0.02  # Vision 95%, telemetry 3%, context 2%
    raw_score = w1 * vision_score + w2 * telemetry_score + w3 * context_score

    # Personalization is disabled
    offset = 0.0

    # Apply offset and clamp between 0.0 and 1.0
    final_score = min(max(raw_score + offset, 0.0), 1.0)
    return final_score

# Update personalization based on user feedback
def update_personalization(profile, label, prediction, alpha=None):
    if alpha is None:
        alpha = profile["user"].get("alpha", 0.001)
    offset = profile["user"].get("offset", 0.0)

    # Simple gradient descent update rule
    error = label - prediction
    offset += alpha * error

    # Store the updated offset
    profile["user"]["offset"] = offset
    save_profile(profile)
    return profile
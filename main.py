# main.py
import cv2
import mediapipe as mp
import time
from utils import (
    RollingWindow, eye_aspect_ratio, mouth_aspect_ratio,
    simulate_telemetry, load_profile, fuse_scores, update_personalization,
    save_profile
)
from alert_manager import AlertManager
import requests
import numpy as np

# --- Constants ---
LEFT_EYE_IDX = [33, 160, 158, 133, 153, 144]
RIGHT_EYE_IDX = [362, 385, 387, 263, 373, 380]
MOUTH_IDX = [61, 291, 0, 17, 37, 84, 39, 87, 40, 88, 178, 318]

# --- ADJUSTED Tunable Parameters ---
# Calibrate these based on your eyes:
# Normal EAR (eyes open): ~0.25-0.30qqqqq
# Blinking/Closing EAR: ~0.15-0.20
EAR_THRESH = 0.20  # Eyes closed threshold
MAR_THRESH = 0.65  # Yawn threshold - higher to avoid false positives

# --- IP Address for Vibration Server ---
PC_IP_ADDRESS = "192.168.206.62"
PHONE_VIBE_ENDPOINT = f"http://{PC_IP_ADDRESS}:5000/vibrate_trigger"

# --- MediaPipe Setup ---
mp_face_mesh = mp.solutions.face_mesh.FaceMesh(
    static_image_mode=False,
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

# --- Initialize Components ---
ear_win = RollingWindow(size=30)
mar_win = RollingWindow(size=30)

profile = load_profile()
alert_mgr = AlertManager()
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Error: Could not open webcam.")
    exit()

time.sleep(1.0)

print("--- System Online ---")
print(f"Personalization profile loaded for 'user', offset: {profile['user']['offset']:.4f}")
print("--- ALERT SYSTEM CONFIGURED ---")
print("  NORMAL: No sound, no popup")
print("  ATTENTION: Popup only - 'Take a rest'")
print("  WARNING: chime_loud.mp3 sound")
print("  DANGER: alert_siren.mp3 sound (plays twice)")
print(f"--- VIBRATION SERVER ENDPOINT: {PHONE_VIBE_ENDPOINT} ---")

# Counter for vibration requests to avoid spamming
last_vibe_time = 0
VIBE_COOLDOWN = 2.0  # seconds between vibration requests

# --- Main Processing Loop ---
while True:
    ret, frame = cap.read()
    if not ret:
        print("Error: Can't receive frame (stream end?). Exiting ...")
        break

    h, w = frame.shape[:2]

    # --- Face Landmark Detection ---
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    rgb.flags.writeable = False
    results = mp_face_mesh.process(rgb)
    rgb.flags.writeable = True

    # --- Initialize Metrics ---
    ear = 0.0
    mar = 0.0
    vision_score = 0.0
    perc = 0.0
    avg_mar = 0.0  # Initialize avg_mar here

    # --- Process if Face Detected ---
    if results.multi_face_landmarks:
        mesh = results.multi_face_landmarks[0]
        lm = [(int(p.x * w), int(p.y * h)) for p in mesh.landmark]

        try:
            if len(lm) > max(max(LEFT_EYE_IDX), max(RIGHT_EYE_IDX), max(MOUTH_IDX)):
                ear = eye_aspect_ratio(lm, LEFT_EYE_IDX, RIGHT_EYE_IDX)
                mar = mouth_aspect_ratio(lm, MOUTH_IDX)
            else:
                ear, mar = 0.0, 0.0
        except Exception as e:
            print(f"Error calculating metrics: {e}")
            ear, mar = 0.0, 0.0

        # Display metrics
        cv2.putText(frame, f"EAR: {ear:.2f}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.putText(frame, f"MAR: {mar:.2f}", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.putText(frame, f"PERCLOS: {perc*100:.1f}%", (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

        # --- Scoring Pipeline ---
        ear_win.push(ear)
        mar_win.push(mar)

        current_win_size = len(ear_win.deque)
        if current_win_size > 0:
            closed_frames = ear_win.count_if(lambda v: v < EAR_THRESH)
            perc = closed_frames / current_win_size
        else:
            perc = 0.0

        avg_mar = mar_win.mean()

        # IMPROVED: More realistic vision scoring
        # PERCLOS interpretation:
        # 0.0-0.15 (0-15%): Normal blinking
        # 0.15-0.30 (15-30%): Frequent blinking - attention needed
        # 0.30-0.50 (30-50%): Eyes closing often - warning
        # 0.50+ (50%+): Eyes closed most of time - danger
        
        # Calculate vision score based on PERCLOS primarily
        if perc < 0.15:
            # Normal blinking range - no concern
            perclos_component = 0.0
        elif perc < 0.30:
            # Frequent blinking - map 0.15-0.30 to score 0.2-0.4
            perclos_component = (perc - 0.15) * 1.33
        elif perc < 0.50:
            # Eyes closing often - map 0.30-0.50 to score 0.4-0.7
            perclos_component = 0.4 + (perc - 0.30) * 1.5
        else:
            # Eyes closed most of time - map 0.50+ to score 0.7-1.0
            perclos_component = 0.7 + min((perc - 0.50) * 0.6, 0.3)
        
        # Yawning component (less weight)
        yawn_component = max(0, (avg_mar - MAR_THRESH)) * 0.8
        
        vision_score = min(1.0, perclos_component + yawn_component)

    else:
        # No face detected
        cv2.putText(frame, "No Face Detected", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

    # --- Get Telemetry and Context ---
    telem = simulate_telemetry()
    telemetry_score = min(1.0, telem["steer_entropy"] * 0.9 + telem["speed_var"] * 0.4)
    context_score = telem["is_night"]

    # --- Fuse Scores ---
    fused_score = fuse_scores(vision_score, telemetry_score, context_score, profile)
    risk_score = round(fused_score * 100)

    # --- Alerting Pipeline ---
    alert_mgr.check_and_trigger(risk_score)

    # --- Display Information ---
    risk_color = (0, 255, 0)  # Green for Normal
    if alert_mgr.state == alert_mgr.STATE_ATTENTION: 
        risk_color = (0, 255, 255)  # Yellow
    elif alert_mgr.state == alert_mgr.STATE_WARNING: 
        risk_color = (0, 165, 255)  # Orange
    elif alert_mgr.state == alert_mgr.STATE_DANGER: 
        risk_color = (0, 0, 255)  # Red

    cv2.putText(frame, f"RISK: {risk_score}", (10, 130), cv2.FONT_HERSHEY_SIMPLEX, 1.0, risk_color, 3)

    # Display state
    state_text = "Unknown"
    if alert_mgr.state == alert_mgr.STATE_NORMAL:
        state_text = "Normal"
    elif alert_mgr.state == alert_mgr.STATE_ATTENTION:
        state_text = "Attention!"
    elif alert_mgr.state == alert_mgr.STATE_WARNING:
        state_text = "Warning!!"
    elif alert_mgr.state == alert_mgr.STATE_DANGER:
        state_text = "DANGER!!!"

    cv2.putText(frame, f"STATE: {state_text}", (10, 170), cv2.FONT_HERSHEY_SIMPLEX, 1.0, risk_color, 3)

    # --- Vibration with Cooldown ---
    if alert_mgr.state == alert_mgr.STATE_DANGER:
        current_time = time.time()
        if current_time - last_vibe_time >= VIBE_COOLDOWN:
            try:
                print("--- Sending Vibrate Signal ---")
                response = requests.get(PHONE_VIBE_ENDPOINT, timeout=0.5)
                last_vibe_time = current_time
                if response.status_code == 200:
                    print("Vibration signal sent successfully")
            except requests.exceptions.RequestException as e:
                print(f"Vibration server error: {e}")

    # --- Debugging Output ---
    print(f"EAR: {ear:.2f}, PERCLOS: {perc:.2f}, MAR: {avg_mar:.2f}, Vision: {vision_score:.2f}, RISK: {risk_score}, STATE: {alert_mgr.state}")

    # --- Display Frame ---
    cv2.imshow("Drowsiness Detection System", frame)

    # --- Handle User Input ---
    key = cv2.waitKey(5) & 0xFF
    if key == ord('q'):
        print("Quit key pressed. Exiting...")
        break
    if key == ord('y'):
        profile = update_personalization(profile, 1.0, fused_score)
        print(f"Feedback 'YES' received. New offset: {profile['user']['offset']:.4f}")
    if key == ord('n'):
        profile = update_personalization(profile, 0.0, fused_score)
        print(f"Feedback 'NO' received. New offset: {profile['user']['offset']:.4f}")

# --- Cleanup ---
print("Releasing resources...")
cap.release()
cv2.destroyAllWindows()
save_profile(profile)
print("System Offline. Profile saved.")
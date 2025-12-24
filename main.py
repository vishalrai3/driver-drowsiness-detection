import os
import sys
import threading
import time
from collections import deque
from scipy.spatial import distance
from imutils import face_utils
from pygame import mixer
import imutils
import dlib
import cv2
from tkinter import *
from twilio.rest import Client
from dotenv import load_dotenv
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import matplotlib.pyplot as plt

# === Load Environment Variables ===
load_dotenv("twilio.env")

# === Twilio Credentials ===
TWILIO_SID = os.getenv("TWILIO_SID")
TWILIO_AUTH_TOKEN = os.getenv("TWILIO_AUTH_TOKEN")
TWILIO_PHONE_NUMBER = os.getenv("TWILIO_PHONE_NUMBER")
TO_PHONE_NUMBER = os.getenv("TO_PHONE_NUMBER")

# === Utility to Access Resources in .exe ===
def resource_path(relative_path):
    try:
        base_path = sys._MEIPASS
    except Exception:
        base_path = os.path.abspath(".")
    return os.path.join(base_path, relative_path)

# === Init Audio Alert ===
mixer.init()
mixer.music.load(resource_path("music.wav"))

# === Send SMS Alert ===
def send_sms_alert():
    try:
        client = Client(TWILIO_SID, TWILIO_AUTH_TOKEN)
        message = client.messages.create(
            body="DROWSINESS ALERT! Please wake up or take a break.",
            from_=TWILIO_PHONE_NUMBER,
            to=TO_PHONE_NUMBER
        )
        print(f"[SMS sent] Message SID: {message.sid}")
    except Exception as e:
        print(f"[SMS failed] {e}")

# === EAR Calculation ===
def eye_aspect_ratio(eye):
    A = distance.euclidean(eye[1], eye[5])
    B = distance.euclidean(eye[2], eye[4])
    C = distance.euclidean(eye[0], eye[3])
    return (A + B) / (2.0 * C)

# === Safe UI Update ===
def update_label(label, text, color=None):
    def _update():
        if label.winfo_exists():
            label.config(text=text)
            if color:
                label.config(fg=color)
    try:
        if label.winfo_exists():
            root.after(0, _update)
    except Exception as e:
        print(f"[Update Error] {e}")

# === Detection Thread Function ===
def start_detection():
    global running, thresh
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        update_label(status_label, "Error: Cannot access camera", "red")
        return

    flag = 0
    frame_check = 25
    sms_sent = False
    last_sms_time = 0
    cooldown = 300

    detect = dlib.get_frontal_face_detector()
    predictor_path = resource_path("shape_predictor_68_face_landmarks.dat")
    if not os.path.exists(predictor_path):
        update_label(status_label, "Error: Missing predictor file", "red")
        return

    predict = dlib.shape_predictor(predictor_path)
    (lStart, lEnd) = face_utils.FACIAL_LANDMARKS_68_IDXS["left_eye"]
    (rStart, rEnd) = face_utils.FACIAL_LANDMARKS_68_IDXS["right_eye"]

    ear_values = deque(maxlen=100)

    while running:
        ret, frame = cap.read()
        if not ret:
            break

        frame = imutils.resize(frame, width=450)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        subjects = detect(gray, 0)

        if not subjects:
            update_label(status_label, "Status: No Face Detected", "orange")
            update_label(drowsy_frame_label, "Frames Drowsy: 0")
            update_label(ear_label, "EAR: --")
            update_graph(list(ear_values), thresh)
            cv2.imshow("Drowsiness Detection", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                print("[Info] Exiting by user request.")
                break
            continue

        for subject in subjects:
            shape = predict(gray, subject)
            shape = face_utils.shape_to_np(shape)

            leftEye = shape[lStart:lEnd]
            rightEye = shape[rStart:rEnd]
            leftEAR = eye_aspect_ratio(leftEye)
            rightEAR = eye_aspect_ratio(rightEye)
            ear = (leftEAR + rightEAR) / 2.0
            ear_values.append(ear)

            cv2.drawContours(frame, [cv2.convexHull(leftEye)], -1, (0, 255, 0), 1)
            cv2.drawContours(frame, [cv2.convexHull(rightEye)], -1, (0, 255, 0), 1)

            cv2.putText(frame, f"EAR: {ear:.2f}", (300, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

            update_label(ear_label, f"EAR: {ear:.2f}")

            if ear < thresh:
                flag += 1
                print(f"Frames Drowsy: {flag}")
                update_label(drowsy_frame_label, f"Frames Drowsy: {flag}")

                if flag >= frame_check:
                    update_label(status_label, "Status: DROWSY", "red")
                    cv2.putText(frame, "DROWSINESS ALERT!", (10, 30),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                    if not mixer.music.get_busy():
                        mixer.music.play()
                    if not sms_sent and (time.time() - last_sms_time) > cooldown:
                        send_sms_alert()
                        sms_sent = True
                        last_sms_time = time.time()
            else:
                if flag >= frame_check:
                    print("Frames Drowsy: 1")
                flag = 0
                sms_sent = False
                update_label(status_label, "Status: Awake", "green")
                update_label(drowsy_frame_label, "Frames Drowsy: 0")

            update_graph(list(ear_values), thresh)

        cv2.imshow("Drowsiness Detection", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            print("[Info] Exiting by user request.")
            break

    cap.release()
    cv2.destroyAllWindows()

# === Start/Stop Handlers ===
def on_start():
    global running, detection_thread
    if not running:
        running = True
        detection_thread = threading.Thread(target=start_detection)
        detection_thread.start()

def on_stop():
    global running
    running = False
    update_label(status_label, "Status: Stopped", "white")
    update_label(ear_label, "EAR: --")
    update_label(drowsy_frame_label, "Frames Drowsy: 0")

def on_exit():
    global running
    running = False
    try:
        root.quit()
        root.destroy()
    except Exception as e:
        print(f"[Exit Error] {e}")

# === Update Graph Function ===
def update_graph(data, threshold):
    clipped_data = [min(max(val, 0.0), 0.5) for val in data]
    line.set_ydata(clipped_data + [0] * (100 - len(clipped_data)))
    threshold_line.set_ydata([threshold] * 100)
    canvas.draw()

# === GUI Setup ===
root = Tk()
root.iconbitmap(resource_path("steering.ico"))  # updated to use steering.ico
root.title("Driver Drowsiness Detector")
root.geometry("360x650")
root.resizable(False, False)


bg_color = "#0f1117"
panel_color = "#1f212b"
accent_color = "#007acc"
danger_color = "#d9534f"
warning_color = "#f0ad4e"
success_color = "#5cb85c"
text_color = "#ffffff"
font_family = "Segoe UI"
root.configure(bg=bg_color)

header = Label(root, text="👁 Driver Drowsiness Detector", fg=accent_color,
               font=(font_family, 14, "bold"), bg=bg_color)
header.pack(pady=(15, 5))

btn_frame = Frame(root, bg=bg_color)
btn_frame.pack(pady=10)

def style_button(button, bg, fg):
    button.configure(bg=bg, fg=fg, font=(font_family, 10, "bold"),
                     width=25, relief="flat", padx=5, pady=5, bd=0,
                     activebackground=bg, activeforeground=fg, highlightthickness=0)

start_btn = Button(btn_frame, text="▶ Start Detection", command=on_start)
style_button(start_btn, success_color, "white")
start_btn.pack(pady=5)

stop_btn = Button(btn_frame, text="⏹ Stop Detection", command=on_stop)
style_button(stop_btn, warning_color, "white")
stop_btn.pack(pady=5)

exit_btn = Button(btn_frame, text="❌ Exit", command=on_exit)
style_button(exit_btn, danger_color, "white")
exit_btn.pack(pady=5)

def update_thresh(val):
    global thresh
    thresh = float(val)

thresh_slider = Scale(root, from_=0.1, to=0.4, resolution=0.01,
                      orient=HORIZONTAL, label="EAR Threshold",
                      bg=bg_color, fg=text_color, troughcolor=panel_color,
                      highlightbackground=bg_color,
                      font=(font_family, 9, "bold"),
                      command=update_thresh)
thresh_slider.set(0.23)
thresh_slider.pack(pady=(0, 10))

status_panel = Frame(root, bg=panel_color, bd=1, relief="flat")
status_panel.pack(pady=15, padx=15, fill="x")

status_label = Label(status_panel, text="Status: Not Running", fg="white",
                     font=(font_family, 11, "bold"), bg=panel_color)
status_label.pack(pady=(10, 4))

ear_label = Label(status_panel, text="EAR: --", fg="cyan",
                  font=(font_family, 11), bg=panel_color)
ear_label.pack(pady=4)

drowsy_frame_label = Label(status_panel, text="Frames Drowsy: 0", fg="#ff79c6",
                           font=(font_family, 11), bg=panel_color)
drowsy_frame_label.pack(pady=(4, 10))

graph_label = Label(root, text="📊 EAR Over Time", fg=accent_color,
                    font=(font_family, 12, "bold"), bg=bg_color)
graph_label.pack(pady=(5, 2))

fig, ax = plt.subplots(figsize=(3.6, 2.6), dpi=100)
ax.set_facecolor("#1e1e1e")
fig.patch.set_facecolor("#1e1e1e")
ax.set_title(" ", color="white", pad=10)
ax.tick_params(colors='white')
ax.set_ylim(0.0, 0.5)
ax.set_xticks([])
ax.set_yticks([0.1, 0.2, 0.3, 0.4])
ax.grid(color='#333333', linestyle='--', linewidth=0.5)

line, = ax.plot([0] * 100, color='cyan', linewidth=1.8)
threshold_line, = ax.plot([0.23] * 100, color='red', linestyle='--', label='Threshold')

ax.legend(loc="upper right", facecolor="#1e1e1e", labelcolor='white', edgecolor='#1e1e1e')

canvas = FigureCanvasTkAgg(fig, master=root)
canvas_widget = canvas.get_tk_widget()
canvas_widget.pack(pady=(0, 20))
canvas.draw()

running = False
detection_thread = None
thresh = 0.23

root.protocol("WM_DELETE_WINDOW", on_exit)
root.mainloop()
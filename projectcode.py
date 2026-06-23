import torch
import cv2
import smtplib
import time
import numpy as np
from email.message import EmailMessage
from ultralytics import YOLO
from ultralytics.nn.tasks import DetectionModel

torch.serialization.add_safe_globals([DetectionModel])

def send_email_alert(count, density, anomaly, capacity):
    sender_email = "enter mail 1 due to my privacy i removed my mails and api"
    receiver_email = "mail2"
    password = "mail1 api"

    msg = EmailMessage()
    msg.set_content(f"""
SMART CROWD MONITORING ALERT

People Count: {count}
Predicted Capacity: {capacity}
Density: {density}
Anomaly: {anomaly}

Status: SAFETY LIMIT REACHED
""")

    msg["Subject"] = "Smart Crowd Monitoring Alert"
    msg["From"] = sender_email
    msg["To"] = receiver_email

    try:
        server = smtplib.SMTP_SSL("smtp.gmail.com", 465)
        server.login(sender_email, password)
        server.send_message(msg)
        server.quit()
        print("Email Sent!")
    except Exception as e:
        print("Email Error:", e)

model = YOLO("yolov8n.pt")

cap = cv2.VideoCapture(0)
cap.set(3, 640)
cap.set(4, 480)

if not cap.isOpened():
    print("Camera not opening")
    exit()

prev_count = 0
last_alert_time = 0
cooldown = 30
frame_skip = 0

count = 0
capacity = 3
density = "LOW"
anomaly = "NORMAL"
color = (0,255,0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame_skip += 1

    if frame_skip % 3 == 0:

        results = model(frame, imgsz=640, verbose=False)

        count = 0
        occupied_area = 0
        total_height = 0

        for r in results:
            for box in r.boxes:
                cls = int(box.cls[0])
                conf = float(box.conf[0])

                if cls == 0 and conf > 0.35:
                    count += 1

                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    box_area = (x2 - x1) * (y2 - y1)
                    occupied_area += box_area
                    total_height += (y2 - y1)

                    cv2.rectangle(frame, (x1,y1), (x2,y2), (0,255,0), 2)

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        bright_area = np.sum(gray > 90)

        h, w = frame.shape[:2]
        frame_area = h * w

        open_ratio = bright_area / frame_area
        occupied_ratio = occupied_area / frame_area

        edges = cv2.Canny(gray, 80, 150)
        edge_ratio = np.sum(edges > 0) / frame_area

        if count > 0:
            avg_height = total_height / count
        else:
            avg_height = 60

        if avg_height > 250:
            distance_factor = 0.5
        elif avg_height > 150:
            distance_factor = 0.8
        else:
            distance_factor = 1.4

        raw_capacity = ((open_ratio * 30) - (occupied_ratio * 20) - (edge_ratio * 10)) * distance_factor

        capacity = int(raw_capacity)

        if capacity < 0:
            capacity = 0

        if capacity > 50:
            capacity = 50

        if count <= capacity * 0.4:
            density = "LOW"
            color = (0,255,0)

        elif count <= capacity * 0.7:
            density = "MEDIUM"
            color = (0,255,255)

        elif count <= capacity:
            density = "HIGH"
            color = (0,165,255)

        else:
            density = "OVERCROWDED"
            color = (0,0,255)

        if count - prev_count >= 3:
            anomaly = "SUDDEN INCREASE"
        elif prev_count - count >= 3:
            anomaly = "SUDDEN DROP"
        else:
            anomaly = "NORMAL"

        prev_count = count

        current_time = time.time()

        if capacity > 0:
            if (count >= capacity or anomaly != "NORMAL") and (current_time - last_alert_time > cooldown):
                send_email_alert(count, density, anomaly, capacity)
                last_alert_time = current_time

    cv2.putText(frame, f"People: {count}", (20,40),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0,0,255), 2)

    cv2.putText(frame, f"AI Capacity: {capacity}", (20,80),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,0), 2)

    cv2.putText(frame, f"Density: {density}", (20,120),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

    cv2.putText(frame, f"Anomaly: {anomaly}", (20,160),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,0,0), 2)

    cv2.imshow("Smart Crowd Monitoring", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
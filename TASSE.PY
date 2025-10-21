from ultralytics import YOLO
import cv2
from datetime import datetime


model = YOLO("yolov8n.pt")


cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("❌ ไม่สามารถเปิดกล้องได้")
    exit()


person_entry_times = {}

while True:
    ret, frame = cap.read()
    if not ret:
        break

 
    results = model.track(frame, persist=True, classes=[0])

   
    annotated_frame = results[0].plot()


    current_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")


    cv2.putText(annotated_frame, f"Current Time: {current_time}", 
                (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)

    
    if results[0].boxes is not None:
        for box in results[0].boxes:
            cls = int(box.cls[0])
            if cls == 0:  
                if box.id is not None:
                    person_id = int(box.id[0])

              
                    if person_id not in person_entry_times:
                        entry_time = datetime.now().strftime("%H:%M:%S")
                        person_entry_times[person_id] = entry_time
                        print(f"🧍‍♂️ คน ID {person_id} เดินเข้ามาเวลา {entry_time}")

             
                    x1, y1, x2, y2 = box.xyxy[0]
                    x1, y1 = int(x1), int(y1)

     
                    cv2.putText(annotated_frame,
                                f"ID:{person_id} In:{person_entry_times[person_id]}",
                                (x1, y1 - 10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

    cv2.putText(annotated_frame, f"People Detected: {len(person_entry_times)}",
                (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)

    cv2.imshow("Person Detection with Time", annotated_frame)


    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()

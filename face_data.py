import cv2
import numpy as np
import os

# Ensure dataset folder exists
dataset_path = "./face_dataset/"
if not os.path.exists(dataset_path):
    os.makedirs(dataset_path)

# Load Haarcascade
face_cascade = cv2.CascadeClassifier("haarcascade_frontalface_alt.xml")
if face_cascade.empty():
    print("❌ Error: Haarcascade file not loaded. Check the path!")
    exit()

cap = cv2.VideoCapture(0)

skip = 0
face_data = []

# Ask for name
file_name = input("Enter the name of person : ")

while True:
    ret, frame = cap.read()
    if not ret:
        continue

    gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray_frame, 1.3, 5)

    if len(faces) == 0:
        cv2.imshow("faces", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
        continue

    # Sort faces by size (pick the largest one)
    faces = sorted(faces, key=lambda x: x[2]*x[3], reverse=True)

    for (x, y, w, h) in faces[:1]:
        # Add padding around face safely
        offset = 10
        x0 = max(0, x-offset)
        y0 = max(0, y-offset)
        x1 = min(frame.shape[1], x+w+offset)
        y1 = min(frame.shape[0], y+h+offset)

        face_section = frame[y0:y1, x0:x1]
        face_section = cv2.resize(face_section, (100, 100))

        skip += 1
        if skip % 10 == 0:
            face_data.append(face_section)
            print("Samples collected:", len(face_data))

        cv2.rectangle(frame, (x,y), (x+w,y+h), (0,255,0), 2)
        cv2.imshow("Face Section", face_section)

    cv2.imshow("faces", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Convert list → numpy array
face_data = np.array(face_data)
face_data = face_data.reshape((face_data.shape[0], -1))
print("Final dataset shape:", face_data.shape)

# Save data
np.save(dataset_path + file_name, face_data)
print("✅ Dataset saved at:", dataset_path + file_name + ".npy")

cap.release()
cv2.destroyAllWindows()

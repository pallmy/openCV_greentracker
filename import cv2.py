import cv2
import numpy as np

# --- LOAD VIDEO FILE ---
cap = cv2.VideoCapture("500shutter.mov")  # put your path here

# --- HSV range for bright green ---
LOWER_GREEN = np.array([30, 50, 50])
UPPER_GREEN = np.array([95, 255, 255])

kernel = np.ones((5, 5), np.uint8)

while True:
    ret, frame = cap.read()
    if not ret:
        break  # end of video

    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, LOWER_GREEN, UPPER_GREEN)

    # Clean mask
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if contours:
        c = max(contours, key=cv2.contourArea)

        if cv2.contourArea(c) > 300:
            # Centroid
            M = cv2.moments(c)
            if M["m00"] != 0:
                cx = int(M["m10"] / M["m00"])
                cy = int(M["m01"] / M["m00"])

                # Tip = farthest point from centroid
                pts = c.reshape(-1, 2)
                center = np.array([cx, cy])
                dists = np.linalg.norm(pts - center, axis=1)
                tip = pts[np.argmax(dists)]
                tx, ty = int(tip[0]), int(tip[1])

                # Draw
                cv2.circle(frame, (cx, cy), 6, (0, 0, 255), -1)   # centroid
                cv2.circle(frame, (tx, ty), 8, (255, 0, 0), -1)   # tip
                cv2.drawContours(frame, [c], -1, (0, 255, 0), 2)

    cv2.imshow("frame", frame)
    cv2.imshow("mask", mask)

    # --- KEY HANDLING (must be INSIDE loop, AFTER imshow) ---
    key = cv2.waitKey(30) & 0xFF

    if key == ord('s'):  # skip 30 seconds
        fps = cap.get(cv2.CAP_PROP_FPS)
        if fps == 0:
            fps = 30  # fallback

        current = cap.get(cv2.CAP_PROP_POS_FRAMES)
        cap.set(cv2.CAP_PROP_POS_FRAMES, current + int(fps * 30))

    elif key == ord('q'):  # quit
        break

# --- AFTER loop ---
cap.release()
cv2.destroyAllWindows()
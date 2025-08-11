import cv2
import numpy as np
import math

# Load the Haar Cascade Classifier for hand detection
hand_cascade = cv2.CascadeClassifier('C:/Users/Razer/Desktop/hund_detection/haar_cascade.xml')

# Set the initial zoom level
zoom = 1.0

# Set the finger count threshold for zooming in/out
zoom_in_finger_count = 1
zoom_out_finger_count = 2

# Initialize finger count and previous finger count
finger_count = 0
prev_finger_count = 0

# Start the video capture
cap = cv2.VideoCapture(0)

while True:
    # Read the next frame from the video capture
    ret, frame = cap.read()

    # Convert the frame to grayscale
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # Detect the user's hand using the Haar Cascade Classifier
    hands = hand_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5)

    # Loop through each hand and count the number of fingers
    finger_count = 0
    for (x, y, w, h) in hands:
        # Crop the hand region of interest (ROI)
        hand_roi = gray[y:y+h, x:x+w]

        # Apply thresholding to the ROI to segment the hand
        _, hand_thresh = cv2.threshold(hand_roi, 0, 255, cv2.THRESH_BINARY_INV+cv2.THRESH_OTSU)

        # Find the contours in the hand ROI
        contours, _ = cv2.findContours(hand_thresh, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)

        # Count the number of fingers based on the contours
        finger_count = 0
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area > 1000:
                # Fit a straight line to the contour to determine its orientation
                (vx, vy, x, y) = cv2.fitLine(cnt, cv2.DIST_L2, 0, 0.01, 0.01)
                angle = math.atan2(vy, vx) * 180 / math.pi

                # Determine whether the contour represents a finger or not
                if angle < -45:
                    angle = 90 + angle
                if angle > 45:
                    angle = 90 - angle
                if angle > 10:
                    finger_count += 1

    # Update the zoom level based on the finger count
    if finger_count > prev_finger_count:
        # Zoom in on one finger
        if finger_count == zoom_in_finger_count:
            zoom *= 2
        # Zoom out on two fingers
        elif finger_count == zoom_out_finger_count:
            zoom /= 2
        prev_finger_count = finger_count

    # Apply the zoom to the frame
    h, w = frame.shape[:2]
    zoomed = cv2.resize(frame, (int(w * zoom), int(h * zoom)))

    # Display the zoomed frame
    cv2.imshow('Zoomed Frame', zoomed)

    # Wait for user input to exit the program
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Release the video capture and close the window
cap.release()
cv2.destroyAllWindows()
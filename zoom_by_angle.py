import cv2
import numpy as np
import math

# Load the Haar Cascade Classifier for hand detection
hand_cascade = cv2.CascadeClassifier('C:/Users/Razer/Desktop/hund_detection/haar_cascade.xml')
cap = cv2.VideoCapture(0)
# Set the initial zoom level
zoom = 1.0

# Start the loop that captures and processes the image
while True:
    # Capture the image from the camera
    ret, frame = cap.read()

    # Convert the image to grayscale
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # Detect the user's hand using the Haar Cascade Classifier
    hands = hand_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5)

    # Loop through each hand and measure the finger angle
    finger_count = 0
    finger_angle_sum = 0
    for (x, y, w, h) in hands:
        # Crop the hand region of interest (ROI)
        hand_roi = gray[y:y+h, x:x+w]

        # Apply thresholding to the ROI to segment the hand
        _, hand_thresh = cv2.threshold(hand_roi, 0, 255, cv2.THRESH_BINARY_INV+cv2.THRESH_OTSU)

        # Find the contours in the hand ROI
        contours, _ = cv2.findContours(hand_thresh, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)

        # Measure the finger angle based on the contours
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
                    finger_angle_sum += angle
                    finger_count += 1

    # Update the zoom level based on the finger angle and finger count
    if finger_count == 1:
        zoom += finger_angle_sum / 90.0
    elif finger_count == 2:
        zoom -= finger_angle_sum / 90.0

    # Apply the zoom to the image
    h, w = frame.shape[:2]
    zoomed = cv2.resize(frame, (int(w * zoom), int(h * zoom)))

    # Display the zoomed image
    cv2.imshow('Zoomed Image', zoomed)

    # Check for user input to exit the program
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Release the camera and close the window
cap.release()
cv2.destroyAllWindows()

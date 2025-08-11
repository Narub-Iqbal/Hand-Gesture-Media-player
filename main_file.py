import cv2
import math
import pyautogui

# Create a VideoCapture object to capture frames from the camera
cap = cv2.VideoCapture(0)

while  True:
    # Capture a frame from the camera
    ret, frame = cap.read()

    # Define the region of interest (ROI) for hand detection
    roi = frame[100:300, 100:300]

    # Convert the ROI to grayscale
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)

    # Apply a Gaussian blur to the grayscale image
    blur = cv2.GaussianBlur(gray, (41, 41), 0)

    # Apply adaptive thresholding to the blurred image to separate the hand from the background
    _, thresh = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # Find contours in the thresholded image
    contours, hierarchy = cv2.findContours(thresh, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)

    # If at least one contour is found
    if len(contours) > 0:
        # Find the contour with the largest area
        max_contour = max(contours, key=cv2.contourArea)

        # Find the convex hull of the max contour
        hull = cv2.convexHull(max_contour)

        # Draw the convex hull on the original frame
        cv2.drawContours(frame, [hull + (100, 100)], -1, (0, 255, 0), 3)

        # Find the number of fingers in the convex hull
        cnt = 0
        for i in range(1, len(hull)):
            angle = math.atan2(hull[i][0][1] - hull[0][0][1], hull[i][0][0] - hull[0][0][0])
            angle = angle * 180 / math.pi
            if angle < 0:
                angle += 360
            if angle > 15 and angle < 165:
                cnt += 1

        # Perform the appropriate action based on the number of fingers detected
        if cnt == 1:
            pyautogui.press('space')  # Play
        elif cnt == 2:
            pyautogui.press('space')  # Pause/Stop
        elif cnt == 3:
            pyautogui.press('volumeup')  # Volume up
        elif cnt == 4:
            pyautogui.press('volumedown')  # Volume down
        elif cnt == 5:
            pyautogui.press('right')  # Forward

    # Display the frame with the detected gesture
    cv2.imshow('frame', frame)

    # Wait for a key press and exit if the user presses 'q'
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Release the camera and close the window
cap.release()
cv2.destroyAllWindows()

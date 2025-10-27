import cv2
import numpy as np
import os
from datetime import datetime
import time

# Configuration Parameters
CAMERA_INDEX = 0  # Default webcam
MIN_AREA = 1000  # Minimum pixel area to trigger motion detection
MOTION_COOLDOWN_SECONDS = 3  # Time between consecutive motion logs
THRESHOLD_DELTA = 25  # Sensitivity of motion detection
BLUR_SIZE = (21, 21)  # Gaussian blur kernel size

def setup_logging():
    """Create logging directory if it doesn't exist."""
    log_dir = "motion_logs"
    if not os.path.exists(log_dir):
        os.makedirs(log_dir)
    return os.path.join(log_dir, "motion_log.txt")

def log_motion(log_file):
    """Log motion event with timestamp."""
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    log_entry = f"{timestamp} - Significant motion detected"
    
    # Write to file
    with open(log_file, "a") as f:
        f.write(log_entry + "\n")
    
    # Print to console
    print(log_entry)

def main():
    # Setup logging
    log_file = setup_logging()
    
    # Initialize video capture
    cap = cv2.VideoCapture(CAMERA_INDEX)
    if not cap.isOpened():
        print("Error: Could not access webcam. Please check if it's connected and not in use.")
        return
    
    # Get first frame for comparison
    ret, frame1 = cap.read()
    if not ret:
        print("Error: Could not read from webcam.")
        return
    
    last_motion_time = 0
    
    print("Motion detection started. Press 'q' to quit.")
    
    while True:
        # Read current frame
        ret, frame2 = cap.read()
        if not ret:
            break
            
        # Convert frames to grayscale and apply Gaussian blur
        gray1 = cv2.cvtColor(frame1, cv2.COLOR_BGR2GRAY)
        gray2 = cv2.cvtColor(frame2, cv2.COLOR_BGR2GRAY)
        gray1 = cv2.GaussianBlur(gray1, BLUR_SIZE, 0)
        gray2 = cv2.GaussianBlur(gray2, BLUR_SIZE, 0)
        
        # Calculate absolute difference between frames
        frame_delta = cv2.absdiff(gray1, gray2)
        thresh = cv2.threshold(frame_delta, THRESHOLD_DELTA, 255, cv2.THRESH_BINARY)[1]
        
        # Dilate thresholded image to fill in holes
        thresh = cv2.dilate(thresh, None, iterations=2)
        
        # Find contours of motion regions
        contours, _ = cv2.findContours(thresh.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        # Process motion regions
        motion_detected = False
        for contour in contours:
            if cv2.contourArea(contour) > MIN_AREA:
                motion_detected = True
                (x, y, w, h) = cv2.boundingRect(contour)
                cv2.rectangle(frame2, (x, y), (x + w, y + h), (0, 255, 0), 2)
        
        # Log motion with cooldown
        current_time = time.time()
        if motion_detected and (current_time - last_motion_time) > MOTION_COOLDOWN_SECONDS:
            log_motion(log_file)
            last_motion_time = current_time
        
        # Display frames
        cv2.imshow("Original Feed", frame2)
        cv2.imshow("Thresholded Motion", thresh)
        
        # Update frame1
        frame1 = frame2.copy()
        
        # Check for 'q' key to quit
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    # Cleanup
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
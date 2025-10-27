import cv2
import numpy as np
import os
import sys
from datetime import datetime
import time

# Configuration Parameters
CAMERA_INDEX = 0
CONF_THRESHOLD = 0.5
TRASH_CAN_ROI = [400, 300, 200, 200]  # [x, y, width, height]
DISPOSAL_COOLDOWN_SECONDS = 3

# For testing purposes, we're using face detection
# This will be replaced with proper object detection in the next version
CLASSES = ["face"]
TRASH_CLASS_IDS = {0}  # Only one class for now - face detection

class ObjectTracker:
    def __init__(self, class_id, bbox, confidence):
        self.class_id = class_id
        self.bbox = bbox
        self.confidence = confidence
        self.last_seen = time.time()
        self.disposed = False
        self.last_disposal_time = 0

def setup_logging():
    """Create logging directory if it doesn't exist."""
    log_dir = "disposal_logs"
    if not os.path.exists(log_dir):
        os.makedirs(log_dir)
    return os.path.join(log_dir, "disposal_log.txt")

def log_disposal(log_file, object_class):
    """Log disposal event with timestamp."""
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    log_entry = f"{timestamp} - {CLASSES[object_class]} disposed in trash area"
    
    # Write to file
    with open(log_file, "a") as f:
        f.write(log_entry + "\n")
    
    # Print to console
    print(log_entry)

def load_model():
    """Load the pre-trained object detection model."""
    try:
        # Use OpenCV's built-in face detection as a temporary replacement
        # This is just for testing - we'll implement proper object detection later
        print("Loading face detection model as temporary placeholder...")
        face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
        return face_cascade
    except Exception as e:
        print(f"Error loading model: {str(e)}")
        return None

def process_frame(frame, face_cascade, tracked_objects):
    """Process a single frame for object detection and tracking."""
    height, width = frame.shape[:2]
    
    # Draw trash can ROI
    cv2.rectangle(frame, 
                 (TRASH_CAN_ROI[0], TRASH_CAN_ROI[1]), 
                 (TRASH_CAN_ROI[0] + TRASH_CAN_ROI[2], TRASH_CAN_ROI[1] + TRASH_CAN_ROI[3]), 
                 (0, 255, 0), 2)
    cv2.putText(frame, "Trash Area", (TRASH_CAN_ROI[0], TRASH_CAN_ROI[1] - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
    
    # Convert frame to grayscale for face detection
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.1, 4)
    
    current_time = time.time()
    new_tracked_objects = []
    
    # Process detections (faces for now)
    for (x, y, w, h) in faces:
        # Check if face overlaps with any existing tracked objects
        tracked = False
        for obj in tracked_objects:
            if (current_time - obj.last_seen) < 1.0:  # Track for up to 1 second
                old_x = obj.bbox[0]
                old_y = obj.bbox[1]
                
                # Simple distance-based tracking
                distance = np.sqrt((old_x - x)**2 + (old_y - y)**2)
                
                if distance < 100:  # Threshold for considering it the same object
                    obj.bbox = (x, y, x+w, y+h)
                    obj.last_seen = current_time
                    tracked = True
                    new_tracked_objects.append(obj)
                    break
        
        if not tracked:
            new_tracked_objects.append(
                ObjectTracker(0, (x, y, x+w, y+h), 1.0)
            )
    
    # Update tracking list
    tracked_objects = new_tracked_objects
    
    # Draw detections and check for disposal
    in_roi = False
    disposed_class_id = None
    
    for obj in tracked_objects:
        startX, startY, endX, endY = obj.bbox
        
        # Check if object is in trash can ROI
        obj_center_x = (startX + endX) // 2
        obj_center_y = (startY + endY) // 2
        
        in_roi = (TRASH_CAN_ROI[0] < obj_center_x < TRASH_CAN_ROI[0] + TRASH_CAN_ROI[2] and
                 TRASH_CAN_ROI[1] < obj_center_y < TRASH_CAN_ROI[1] + TRASH_CAN_ROI[3])
        
        # Draw bounding box
        color = (0, 255, 0) if in_roi else (0, 255, 255)
        cv2.rectangle(frame, (startX, startY), (endX, endY), color, 2)
        
        # Add label
        label = f"{CLASSES[obj.class_id]}: {obj.confidence * 100:.1f}%"
        y = startY - 15 if startY - 15 > 15 else startY + 15
        cv2.putText(frame, label, (startX, y),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
        
        if in_roi:
            disposed_class_id = obj.class_id
            break
    
    return tracked_objects, in_roi, disposed_class_id

def main():
    # Setup logging
    log_file = setup_logging()
    
    # Load the model
    net = load_model()
    if net is None:
        return
    
    # Initialize video capture
    cap = cv2.VideoCapture(CAMERA_INDEX)
    if not cap.isOpened():
        print("Error: Could not access webcam. Please check if it's connected and not in use.")
        return
    
    print("Smart Trash Tracker started. Press 'q' to quit.")
    
    tracked_objects = []
    last_disposal_time = 0
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        # Process frame for detection and tracking
        tracked_objects, in_roi, disposed_class_id = process_frame(frame, net, tracked_objects)
        
        # Handle disposal events
        current_time = time.time()
        if in_roi and (current_time - last_disposal_time) > DISPOSAL_COOLDOWN_SECONDS:
            log_disposal(log_file, disposed_class_id)
            last_disposal_time = current_time
            
            # Display disposal message
            cv2.putText(frame, "TRASH DISPOSED!", (50, 50),
                       cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 3)
        
        # Display the frame
        cv2.imshow("Smart Trash Tracker Feed", frame)
        
        # Check for 'q' key to quit
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    # Cleanup
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
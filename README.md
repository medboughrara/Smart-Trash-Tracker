# Smart Trash Tracker

An intelligent computer vision system that detects and tracks common trash items using your computer's webcam, and logs when items are disposed of in a designated area.

## Requirements

- Operating System: Windows, Linux, or macOS
- Python 3.x
- Webcam (built-in or USB)

## Setup Instructions

1. Install Python (if not already installed):
   - Visit [Python's official website](https://www.python.org/downloads/)
   - Download and install Python 3.x for your operating system
   - During installation on Windows, make sure to check "Add Python to PATH"

2. Install Required Packages:
   Open a terminal/command prompt and run:
   ```bash
   pip install opencv-python numpy
   ```

3. Download Project Files:
   - Ensure all project files are in the same directory:
     - `motion_detector.py`
     - `run.bat` (for Windows)
     - `run.sh` (for Linux/macOS)
   - The script will automatically create a `motion_logs` folder when run

## How to Run

### Windows:
- Double-click `run.bat`
- OR open a command prompt and run: `python motion_detector.py`

### Linux/macOS:
- Open terminal in the project directory
- Make the run script executable: `chmod +x run.sh`
- Run with: `./run.sh`
- OR run directly: `python3 motion_detector.py`

To quit the application, press 'q' while the video window is active.

## Configuration

The following parameters can be adjusted in `motion_detector.py`:

- `CAMERA_INDEX`: Camera device index (default: 0 for primary webcam)
- `MIN_AREA`: Minimum pixel area to trigger motion detection (default: 500)
- `MOTION_COOLDOWN_SECONDS`: Time between consecutive motion logs (default: 3)
- `THRESHOLD_DELTA`: Sensitivity of motion detection (default: 25)
- `BLUR_SIZE`: Blur kernel size for noise reduction (default: (21, 21))

## Output

1. Video Windows:
   - "Original Feed": Live webcam feed with motion detection boxes
   - "Thresholded Motion": Black and white visualization of detected motion

2. Logs:
   - Location: `motion_logs/motion_log.txt`
   - Format: Timestamp + Motion event description
   - Example: "2025-09-24 14:30:45 - Significant motion detected"
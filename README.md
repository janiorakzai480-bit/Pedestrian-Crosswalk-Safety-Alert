# Pedestrian Crosswalk Safety Alert for Autonomous Vehicles

## Project Overview

This project is a computer vision-based safety alert system designed to detect pedestrians and crosswalks in road scenes using a custom-trained YOLOv8 model.

The application uses Streamlit to provide an interface for uploading road images and videos, detecting objects, and displaying visual risk alerts.

## Main Features

- Pedestrian detection
- Crosswalk detection
- Image upload and analysis
- Video upload and frame-by-frame analysis
- Visual risk assessment
- HIGH RISK, CAUTION, LOW RISK and NO PEDESTRIAN DETECTED alerts
- Annotated detection results

## Technologies Used

- Python
- YOLOv8 (Ultralytics)
- OpenCV
- Streamlit
- NumPy
- Pillow

## Model Information

The custom-trained YOLOv8 model contains two classes:

| Class ID | Class Name |
|---|---|
| 0 | Crosswalk |
| 1 | Pedestrian |

Model file: `models/best.pt`

## Project Structure

```text
Pedestrian-Crosswalk-Safety-Alert/
│
├── app.py
├── README.md
├── requirements.txt
├── .gitignore
│
└── models/
    └── best.pt
```

## Installation

Clone the repository:

```bash
git clone https://github.com/janiorakzai480-bit/Pedestrian-Crosswalk-Safety-Alert.git
cd Pedestrian-Crosswalk-Safety-Alert
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Run the Application

```bash
streamlit run app.py
```

Open the local URL displayed by Streamlit in your browser.

## Risk Assessment

The current system uses visual bounding-box proximity between detected pedestrians and crosswalks to generate alerts.

- HIGH RISK: Visual overlap with the expanded crosswalk region.
- CAUTION: Pedestrian detected but crosswalk is not detected.
- LOW RISK: Pedestrian and crosswalk detected without visual overlap.
- NO PEDESTRIAN DETECTED: No pedestrian detected by the model.

## Important Limitations

This is an academic software prototype. Its visual risk assessment is a heuristic, not a validated collision prediction system.

It does not currently calculate actual vehicle speed, physical distance, time-to-collision (TTC), or guarantee road safety. Detection errors and missed pedestrians are possible.

The system does not directly control an autonomous vehicle.

## Future Improvements

- Pedestrian tracking
- Motion and direction analysis
- Time-to-collision estimation
- Improved pedestrian detection accuracy
- Real-time webcam support
- Audio safety alerts

## Author

Developed as an academic project:
**Pedestrian Crosswalk Safety Alert for Autonomous Vehicles**

GitHub: https://github.com/janiorakzai480-bit/Pedestrian-Crosswalk-Safety-Alert


## Video Demonstrations

The following sample videos demonstrate the project:

### 1. Original Road Video
- File: `original_road_video.mp4`
- Size: 29.57 MB

[View / Download Original Road Video](https://github.com/janiorakzai480-bit/Pedestrian-Crosswalk-Safety-Alert/blob/main/sample_videos/original_road_video.mp4)

### 2. AI Detection Output Video
- File: `detection_output_video.mp4`
- Size: 86.81 MB

[View / Download AI Detection Output](https://github.com/janiorakzai480-bit/Pedestrian-Crosswalk-Safety-Alert/blob/main/sample_videos/detection_output_video.mp4)

These videos demonstrate the original road scene and the YOLO-based pedestrian and crosswalk detection results.

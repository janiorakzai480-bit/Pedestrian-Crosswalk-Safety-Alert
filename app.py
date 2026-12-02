
import streamlit as st
import cv2
import numpy as np
import os
import tempfile
from PIL import Image
from ultralytics import YOLO

# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Pedestrian Crosswalk Safety Alert",
    page_icon="🚦",
    layout="wide"
)

MODEL_PATH = "os.path.join(os.path.dirname(os.path.abspath(__file__)), "models", "best.pt")"

# ==========================================
# 2. LOAD YOLO MODEL
# ==========================================

@st.cache_resource
def load_model():
    return YOLO(MODEL_PATH)

model = load_model()

# ==========================================
# 3. RISK ASSESSMENT FUNCTION
# ==========================================

def assess_risk(pedestrians, crosswalks):

    if len(pedestrians) == 0:
        return "NO PEDESTRIAN DETECTED"

    if len(crosswalks) == 0:
        return "CAUTION"

    concerning_proximity = False

    for pedestrian in pedestrians:

        px1, py1, px2, py2 = pedestrian

        for crosswalk in crosswalks:

            cx1, cy1, cx2, cy2 = crosswalk

            width = cx2 - cx1
            height = cy2 - cy1

            # Expand crosswalk visual region
            margin_x = width * 0.20
            margin_y = height * 0.20

            ex1 = cx1 - margin_x
            ey1 = cy1 - margin_y
            ex2 = cx2 + margin_x
            ey2 = cy2 + margin_y

            overlap = (
                px1 <= ex2 and px2 >= ex1 and
                py1 <= ey2 and py2 >= ey1
            )

            if overlap:
                concerning_proximity = True

    if concerning_proximity:
        return "HIGH RISK"

    return "LOW RISK"


# ==========================================
# 4. DETECTION FUNCTION
# ==========================================

def detect_objects(image):

    results = model.predict(
        source=image,
        conf=confidence,
        imgsz=640,
        verbose=False
    )

    result = results[0]

    pedestrians = []
    crosswalks = []

    for box in result.boxes:

        class_id = int(box.cls[0])
        coords = box.xyxy[0].cpu().numpy()

        if class_id == 0:
            crosswalks.append(coords)

        elif class_id == 1:
            pedestrians.append(coords)

    annotated = result.plot()

    annotated = cv2.cvtColor(
        annotated,
        cv2.COLOR_BGR2RGB
    )

    risk = assess_risk(pedestrians, crosswalks)

    return annotated, pedestrians, crosswalks, risk


# ==========================================
# 5. APPLICATION TITLE
# ==========================================

st.title("🚦 Pedestrian Crosswalk Safety Alert")

st.write(
    "AI-based system for pedestrian detection, "
    "crosswalk detection and visual risk assessment."
)

st.divider()

# ==========================================
# 6. INPUT SELECTION
# ==========================================

input_type = st.radio(
    "Select Input Type",
    ["Image Upload", "Video Upload"],
    horizontal=True
)

confidence = st.slider(
    "Detection Confidence",
    min_value=0.10,
    max_value=0.90,
    value=0.25,
    step=0.05
)

st.divider()


# ==========================================
# 7. IMAGE PROCESSING
# ==========================================

if input_type == "Image Upload":

    st.subheader("📷 Upload Road Image")

    uploaded_image = st.file_uploader(
        "Choose an image",
        type=["jpg", "jpeg", "png"],
        key="image_upload"
    )

    if uploaded_image is not None:

        image = Image.open(uploaded_image).convert("RGB")
        image_array = np.array(image)

        st.image(
            image,
            caption="Uploaded Road Image",
            use_container_width=True
        )

        if st.button("Detect and Assess Image Risk"):

            with st.spinner("Analyzing image..."):

                annotated, pedestrians, crosswalks, risk = (
                    detect_objects(image_array)
                )

            st.subheader("Detection Results")

            col1, col2 = st.columns(2)

            col1.metric(
                "Pedestrians Detected",
                len(pedestrians)
            )

            col2.metric(
                "Crosswalks Detected",
                len(crosswalks)
            )

            st.image(
                annotated,
                caption="YOLOv8 Detection Output",
                use_container_width=True
            )

            st.subheader("🚦 Risk Assessment")

            if risk == "HIGH RISK":
                st.error("🔴 HIGH RISK")

            elif risk == "CAUTION":
                st.warning("🟡 CAUTION")

            elif risk == "LOW RISK":
                st.success("🟢 LOW RISK")

            else:
                st.info("NO PEDESTRIAN DETECTED")

            st.write("Assessment:", risk)


# ==========================================
# 8. VIDEO PROCESSING
# ==========================================

elif input_type == "Video Upload":

    st.subheader("🎥 Upload Road Video")

    uploaded_video = st.file_uploader(
        "Choose a video",
        type=["mp4", "avi", "mov", "mkv"],
        key="video_upload"
    )

    if uploaded_video is not None:

        st.video(uploaded_video)

        if st.button("Process Video and Assess Risk"):

            input_path = None
            output_path = None

            try:

                # Save uploaded video temporarily
                with tempfile.NamedTemporaryFile(
                    delete=False,
                    suffix=".mp4"
                ) as input_file:

                    input_file.write(uploaded_video.getvalue())
                    input_path = input_file.name

                cap = cv2.VideoCapture(input_path)

                if not cap.isOpened():
                    raise RuntimeError("Unable to open uploaded video.")

                fps = cap.get(cv2.CAP_PROP_FPS)

                if fps <= 0:
                    fps = 20.0

                width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

                total_frames = int(
                    cap.get(cv2.CAP_PROP_FRAME_COUNT)
                )

                if width <= 0 or height <= 0:
                    raise RuntimeError("Invalid video dimensions.")

                # Create processed video
                output_file = tempfile.NamedTemporaryFile(
                    delete=False,
                    suffix=".mp4"
                )

                output_path = output_file.name
                output_file.close()

                fourcc = cv2.VideoWriter_fourcc(*"mp4v")

                writer = cv2.VideoWriter(
                    output_path,
                    fourcc,
                    fps,
                    (width, height)
                )

                if not writer.isOpened():
                    raise RuntimeError("Unable to create output video.")

                frame_number = 0

                risk_counts = {
                    "HIGH RISK": 0,
                    "CAUTION": 0,
                    "LOW RISK": 0,
                    "NO PEDESTRIAN DETECTED": 0
                }

                max_pedestrians = 0
                max_crosswalks = 0

                progress = st.progress(0)
                status = st.empty()

                while True:

                    ret, frame = cap.read()

                    if not ret:
                        break

                    frame_rgb = cv2.cvtColor(
                        frame,
                        cv2.COLOR_BGR2RGB
                    )

                    annotated, pedestrians, crosswalks, risk = (
                        detect_objects(frame_rgb)
                    )

                    # Count frame-level risk
                    risk_counts[risk] += 1

                    max_pedestrians = max(
                        max_pedestrians,
                        len(pedestrians)
                    )

                    max_crosswalks = max(
                        max_crosswalks,
                        len(crosswalks)
                    )

                    # Add risk label on frame
                    color = {
                        "HIGH RISK": (255, 0, 0),
                        "CAUTION": (255, 200, 0),
                        "LOW RISK": (0, 200, 0),
                        "NO PEDESTRIAN DETECTED": (150, 150, 150)
                    }[risk]

                    cv2.putText(
                        annotated,
                        risk,
                        (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        1,
                        color,
                        2
                    )

                    # Convert RGB to BGR for video writer
                    output_frame = cv2.cvtColor(
                        annotated,
                        cv2.COLOR_RGB2BGR
                    )

                    writer.write(output_frame)

                    frame_number += 1

                    if total_frames > 0:
                        progress.progress(
                            min(frame_number / total_frames, 1.0)
                        )

                    status.write(
                        f"Processing frame {frame_number} / "
                        f"{total_frames if total_frames > 0 else 'Unknown'}"
                    )

                cap.release()
                writer.release()

                if frame_number == 0:
                    raise RuntimeError("No frames could be processed.")

                progress.progress(1.0)
                status.success("Video processing completed!")

                # ==================================
                # 9. VIDEO RESULTS
                # ==================================

                st.subheader("Video Detection Summary")

                col1, col2, col3 = st.columns(3)

                col1.metric(
                    "Frames Processed",
                    frame_number
                )

                col2.metric(
                    "Maximum Pedestrians in a Frame",
                    max_pedestrians
                )

                col3.metric(
                    "Maximum Crosswalks in a Frame",
                    max_crosswalks
                )

                st.subheader("Risk Assessment Summary")

                for risk_name, count in risk_counts.items():
                    st.write(f"**{risk_name}:** {count} frames")

                st.subheader("Processed Video")

                st.video(output_path)

                with open(output_path, "rb") as video_file:

                    st.download_button(
                        label="Download Processed Video",
                        data=video_file.read(),
                        file_name="pedestrian_safety_output.mp4",
                        mime="video/mp4"
                    )

            except Exception as e:

                st.error(f"Video processing error: {e}")

            finally:

                if input_path and os.path.exists(input_path):
                    os.remove(input_path)

                if output_path and os.path.exists(output_path):
                    os.remove(output_path)


# ==========================================
# 10. RESEARCH LIMITATION
# ==========================================

st.divider()

st.info(
    "Research limitation: The current risk assessment is based on "
    "visual proximity between pedestrian and crosswalk bounding boxes. "
    "It does not confirm an actual collision. Vehicle speed, physical "
    "distance, movement direction and time-to-collision require "
    "additional video analysis and calibration."
)

st.caption(
    "Academic Research Prototype | YOLOv8n | Streamlit | "
    "Pedestrian Crosswalk Safety Alert"
)

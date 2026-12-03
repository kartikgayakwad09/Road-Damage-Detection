
# =====================================================
# AI BASED ROAD DAMAGE DETECTION USING DRONE IMAGES
# FINAL B.TECH AIML MINOR PROJECT
# CAPTCHA + IMAGE + FOLDER + ZIP + VIDEO + REPAIR
# =====================================================

# 1. INSTALL LIBRARIES



# =====================================================
# 2. IMPORT LIBRARIES
# =====================================================

import streamlit as st
import threading
import cv2
import torch
import secrets
import zipfile
import tempfile
import shutil
import time
import math
import subprocess
import io
import numpy as np
from PIL import ImageOps
import pandas as pd

from pathlib import Path
from collections import Counter
from ultralytics import YOLO
from PIL import Image
from captcha.image import ImageCaptcha



# =====================================================
# 3. LOAD MULTI-CLASS TRAINED MODEL
# =====================================================

model_path = Path(__file__).resolve().parent / "best.pt"
if not model_path.is_file():
    raise FileNotFoundError("Upload best.pt alongside app.py")

@st.cache_resource
def load_model():
    return YOLO(str(model_path)), threading.Lock()

model, inference_lock = load_model()
device = "cpu"
torch.set_num_threads(2)

print("Model Loaded Successfully!")
print("Model Path:", model_path)
print("Damage Classes:", model.names)
print("Device:", device)

if len(model.names) < 2:

    raise ValueError(
        "Old single-class model detected. "
        "Upload your new multi-class best.pt."
    )

# =====================================================
# 4. CAPTCHA SECURITY SYSTEM
# =====================================================

def generate_captcha():

    characters = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"

    code = "".join(
        secrets.choice(characters)
        for _ in range(5)
    )

    generator = ImageCaptcha(
        width=300,
        height=110
    )

    image = generator.generate_image(code)

    challenge = {
        "code": code,
        "expires": time.time() + 300
    }

    return image, challenge


# 5. ROAD REPAIR RECOMMENDATION DATABASE
# =====================================================

repair_database = {

    "pothole": {
        "name": "Pothole",
        "method": "Asphalt Patching",
        "material": "Hot or Cold Mix Asphalt",
        "solution": (
            "Remove loose material, clean the pothole, "
            "inspect its depth, fill with suitable "
            "asphalt mixture and compact properly."
        )
    },

    "crack": {
        "name": "Road Crack",
        "method": "Crack Inspection and Sealing",
        "material": "Bitumen-based Crack Sealant",
        "solution": (
            "Inspect crack width and depth. Clean "
            "the crack and apply suitable sealant. "
            "Structural cracks may require deeper repair."
        )
    },

    "damage": {
        "name": "General Road Damage",
        "method": "Surface Inspection and Rehabilitation",
        "material": "Asphalt and Aggregate",
        "solution": (
            "Inspect the damaged pavement and determine "
            "whether patching, resurfacing or "
            "structural repair is required."
        )
    },

    "pothole water": {
        "name": "Water Filled Pothole",
        "method": "Drainage Improvement and Patching",
        "material": "Asphalt Mixture and Aggregate",
        "solution": (
            "Remove accumulated water, inspect drainage, "
            "clean the damaged area and repair using "
            "suitable asphalt mixture."
        )
    },

    "pothole water m": {
        "name": "Pothole Water M",
        "method": "Physical Inspection",
        "material": "To be determined after inspection",
        "solution": (
            "Confirm the dataset class definition. "
            "Inspect water accumulation, pavement "
            "condition and damage depth before repair."
        )
    },

    "d00": {
        "name": "Longitudinal Crack",
        "method": "Crack Sealing",
        "material": "Bitumen Sealant",
        "solution": (
            "Inspect the crack and apply suitable "
            "sealant where appropriate."
        )
    },

    "d10": {
        "name": "Transverse Crack",
        "method": "Flexible Crack Sealing",
        "material": "Flexible Bitumen Sealant",
        "solution": (
            "Clean the crack and apply flexible "
            "sealant after inspection."
        )
    },

    "d20": {
        "name": "Alligator Crack",
        "method": "Structural Repair",
        "material": "Asphalt and Aggregate Base",
        "solution": (
            "Inspect pavement base and reconstruct "
            "failed layers where necessary."
        )
    }
}

aliases = {
    "potholes": "pothole",
    "pot hole": "pothole",
    "pot holes": "pothole",
    "cracks": "crack",
    "road crack": "crack",
    "road cracks": "crack",
    "road damage": "damage",
    "water filled pothole": "pothole water",
    "longitudinal crack": "d00",
    "transverse crack": "d10",
    "alligator crack": "d20",
    "d40": "pothole"
}

extensions = {
    ".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"
}


def get_repair_info(damage):

    key = damage.lower().strip()

    key = key.replace("_", " ").replace("-", " ")

    key = " ".join(key.split())

    key = aliases.get(key, key)

    return repair_database.get(
        key,
        {
            "name": damage,
            "method": "Physical Inspection",
            "material": "To be determined",
            "solution": (
                "Consult a qualified road engineer "
                "to determine the appropriate repair."
            )
        }
    )


# =====================================================
# 6. COMMON REPAIR REPORT FUNCTION
# =====================================================

def create_repair_report(counts):

    report = "ROAD REPAIR RECOMMENDATIONS\n"
    report += "=" * 50 + "\n\n"

    for damage, count in counts.items():

        info = get_repair_info(damage)

        report += (
            f"Damage Type: {info['name']}\n"
            f"Detected Quantity: {count}\n"
            f"Repair Method: {info['method']}\n"
            f"Required Material: {info['material']}\n"
            f"Repair Solution: {info['solution']}\n"
            + "-" * 50 + "\n\n"
        )

    if not counts:

        report += (
            "No damage confirmed by the model.\n"
            "This does not guarantee a damage-free road.\n"
        )

    report += (
        "\nIMPORTANT:\n"
        "These are preliminary recommendations. "
        "Actual repair decisions require physical "
        "inspection by a qualified road engineer."
    )

    return report


# =====================================================
# 7. IMAGE, FOLDER AND ZIP DETECTION
# =====================================================

def process_images(
    verified,
    single_image,
    photo_folder,
    zip_file,
    confidence,
    job_root,
    progress=lambda *args, **kwargs: None,
    imgsz=960,
    tiled=False
):

    if verified is not True:

        raise ValueError(
            "Complete CAPTCHA verification first."
        )

    work_dir = Path(tempfile.mkdtemp(dir=job_root))

    input_dir = work_dir / "input"
    output_dir = work_dir / "detected"

    input_dir.mkdir()
    output_dir.mkdir()

    image_paths = []
    gallery = []
    evidence = []
    total_counts = Counter()
    csv_rows = []
    errors = []

    # Single image upload

    if single_image:
        image_paths.append(Path(single_image))

    # Complete photo folder upload

    if photo_folder:

        for photo in photo_folder:

            path = Path(photo)

            if path.suffix.lower() in extensions:

                image_paths.append(path)

    # ZIP file upload

    if zip_file:

        try:

            with zipfile.ZipFile(zip_file, "r") as z:

                members = [

                    item for item in z.infolist()

                    if not item.is_dir()

                    and Path(item.filename)
                    .suffix.lower() in extensions
                ]

                total_size = sum(
                    item.file_size for item in members
                )

                if total_size > 500 * 1024 * 1024:

                    raise ValueError(
                        "ZIP images exceed 500 MB."
                    )

                if len(members) > 200:

                    raise ValueError(
                        "Maximum 200 images allowed."
                    )

                for i, item in enumerate(members):

                    destination = input_dir / (
                        f"{i}_{Path(item.filename).name}"
                    )

                    with z.open(item) as source:

                        with open(destination, "wb") as target:

                            shutil.copyfileobj(
                                source, target
                            )

                    image_paths.append(destination)

        except zipfile.BadZipFile:

            raise ValueError("Invalid ZIP file.")

    if not image_paths:

        raise ValueError(
            "Upload an image, photo folder or ZIP file."
        )

    if len(image_paths) > 200:

        raise ValueError(
            "Maximum 200 images per request."
        )

    report = "ROAD DAMAGE DETECTION REPORT\n"
    report += "=" * 50 + "\n\n"

    successful = 0

    # Process all uploaded images

    for i, path in enumerate(image_paths):

        progress(
            i / len(image_paths),
            desc=f"Processing Image {i+1}/{len(image_paths)}"
        )

        try:

            with Image.open(path) as img:
                image = ImageOps.exif_transpose(img).convert("RGB")
            frame = cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR)
            output, detections = detect_frame(frame, confidence, imgsz, tiled)
            classes = [d[0] for d in detections]
            scores = [d[1] for d in detections]

            save_path = output_dir / (
                f"detected_{i+1}.jpg"
            )

            if not cv2.imwrite(str(save_path), output):

                raise RuntimeError("Image save failed")

            gallery.append(
                (str(save_path), path.name)
            )

            counts = Counter(
                c
                for c in classes
            )

            total_counts.update(counts)

            evidence.append((path.name, jpeg_bytes(frame), jpeg_bytes(output)))
            successful += 1

            report += f"Image: {path.name}\n"

            report += (
                f"Detected Defects: {len(classes)}\n"
            )

            for damage, count in counts.items():

                report += f"{damage}: {count}\n"

            for j, (cls, score) in enumerate(
                zip(classes, scores)
            ):

                damage = cls

                info = get_repair_info(damage)

                report += (
                    f"Detection {j+1}: {damage} | "
                    f"Confidence: {score*100:.2f}%\n"
                )

                csv_rows.append({
                    "Image": path.name,
                    "Damage Type": damage,
                    "Confidence (%)": round(score*100, 2),
                    "Repair Method": info["method"],
                    "Repair Material": info["material"],
                    "Recommendation": info["solution"]
                })

            if not classes:

                report += "No damage detected.\n"

            report += "-" * 50 + "\n"

        except Exception as e:

            errors.append(f"{path.name}: {str(e)}")

    # Image analysis summary

    summary = f"""
## Image Analysis Summary

| Parameter | Result |
|---|---:|
| Uploaded Images | {len(image_paths)} |
| Processed Images | {successful} |
| Failed Images | {len(errors)} |
| Total Detected Defects | {sum(total_counts.values())} |

### Damage Classification

| Damage Type | Count |
|---|---:|
"""

    for damage in model.names.values():

        summary += (
            f"| {damage} | "
            f"{total_counts.get(damage, 0)} |\n"
        )

    summary += (
        "\n*Counts are detections, "
        "not necessarily unique road defects.*"
    )

    report = (
        f"Total Images: {len(image_paths)}\n"
        f"Processed Images: {successful}\n"
        f"Failed Images: {len(errors)}\n"
        f"Total Defects: {sum(total_counts.values())}\n\n"
        + report
    )

    if errors:

        report += "\nPROCESSING ERRORS\n"

        report += "\n".join(errors)

    repair_report = create_repair_report(total_counts)

    # Save image reports

    (output_dir / "damage_report.txt").write_text(
        report,
        encoding="utf-8"
    )

    (output_dir / "repair_report.txt").write_text(
        repair_report,
        encoding="utf-8"
    )

    columns = [
        "Image",
        "Damage Type",
        "Confidence (%)",
        "Repair Method",
        "Repair Material",
        "Recommendation"
    ]

    df = pd.DataFrame(csv_rows, columns=columns)

    df.to_csv(
        output_dir / "road_damage_report.csv",
        index=False
    )

    result_zip = shutil.make_archive(
        str(work_dir / "Road_Damage_Results"),
        "zip",
        str(output_dir)
    )

    progress(1, desc="Image Analysis Completed!")

    return (
        summary,
        gallery,
        report,
        repair_report,
        df,
        result_zip,
        evidence
    )


# =====================================================
# 8. VIDEO ROAD DAMAGE DETECTION
# MAXIMUM VIDEO DURATION: 120 SECONDS
# =====================================================

def process_video(
    verified,
    video_path,
    confidence,
    processing_fps,
    job_root,
    progress=lambda *args, **kwargs: None,
    imgsz=960,
    tracker="botsort.yaml"
):

    if verified is not True:

        raise ValueError(
            "Complete CAPTCHA verification first."
        )

    if not video_path:

        raise ValueError("Please upload a road video.")

    # Check actual video duration using FFprobe

    probe = subprocess.run(
        [
            "ffprobe",
            "-v", "error",
            "-show_entries", "format=duration",
            "-of", "default=noprint_wrappers=1:nokey=1",
            str(video_path)
        ],
        capture_output=True,
        text=True
    )

    try:
        duration = float(probe.stdout.strip())
    except ValueError:
        raise ValueError("Unable to read video duration.")

    if not math.isfinite(duration) or duration <= 0:

        raise ValueError("Invalid video duration.")

    if duration > 120:

        raise ValueError(
            "Video is longer than 2 minutes. "
            "Please upload a video of maximum 120 seconds."
        )

    # Open video

    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():

        raise ValueError("Unable to open video.")

    fps = cap.get(cv2.CAP_PROP_FPS)

    total_frames = int(
        cap.get(cv2.CAP_PROP_FRAME_COUNT)
    )

    if not math.isfinite(fps) or fps <= 0:

        cap.release()

        raise ValueError("Invalid video FPS.")

    width = int(
        cap.get(cv2.CAP_PROP_FRAME_WIDTH)
    )

    height = int(
        cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
    )

    if width <= 0 or height <= 0:

        cap.release()

        raise ValueError("Invalid video dimensions.")

    # Resize for faster processing

    scale = min(1, 1600 / max(width, height))

    width = max(2, int(width * scale) // 2 * 2)

    height = max(2, int(height * scale) // 2 * 2)

    # Select frame processing speed

    frame_skip = max(
        1, round(fps / processing_fps)
    )

    output_fps = fps / frame_skip

    work_dir = Path(tempfile.mkdtemp(dir=job_root))

    raw_video = work_dir / "raw_detection.mp4"

    output_video = work_dir / "Detected_Road_Video.mp4"

    # Separate tracker for each video

    video_model = YOLO(str(model_path))

    writer = cv2.VideoWriter(
        str(raw_video),
        cv2.VideoWriter_fourcc(*"mp4v"),
        output_fps,
        (width, height)
    )

    if not writer.isOpened():

        cap.release()

        raise ValueError("Unable to create output video.")

    total_counts = Counter()

    tracked_damage = {}

    detection_records = []
    evidence = []
    first_pair = None

    frame_number = 0

    processed_frames = 0

    total_frame_detections = 0

    # =================================================
    # 9. PROCESS VIDEO FRAMES
    # =================================================

    try:

        while frame_number < math.ceil(120 * fps):

            success, frame = cap.read()

            if not success:
                break

            frame_number += 1

            if (frame_number - 1) % frame_skip != 0:

                continue

            frame = cv2.resize(
                frame,
                (width, height)
            )

            # YOLO detection with ByteTrack

            result = video_model.track(
                source=frame,
                persist=True,
                tracker=tracker,
                conf=confidence,
                imgsz=imgsz,
                device=device,
                verbose=False
            )[0]

            annotated_frame = result.plot(
                labels=True,
                conf=True,
                line_width=2
            )

            boxes = result.boxes

            if boxes is not None:

                total_frame_detections += len(boxes)

            new_track = False

            # Track damage objects

            if boxes is not None and boxes.id is not None:

                ids = boxes.id.int().cpu().tolist()

                classes = boxes.cls.int().cpu().tolist()

                scores = boxes.conf.cpu().tolist()

                for track_id, cls, score in zip(
                    ids, classes, scores
                ):

                    damage = result.names[cls]

                    if track_id not in tracked_damage:

                        new_track = True
                        tracked_damage[track_id] = damage

                        total_counts[damage] += 1

                        timestamp = round(
                            (frame_number - 1) / fps,
                            2
                        )

                        info = get_repair_info(damage)

                        detection_records.append({

                            "Track ID": track_id,

                            "Time (Seconds)": timestamp,

                            "Damage Type": damage,

                            "Confidence (%)": round(
                                score * 100, 2
                            ),

                            "Repair Method": info["method"],

                            "Repair Material": info["material"],

                            "Recommendation": info["solution"]
                        })

            # Display tracking information

            cv2.putText(
                annotated_frame,
                f"Tracked Damage: {len(tracked_damage)}",
                (15, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 255),
                2
            )

            timestamp = (frame_number - 1) / fps

            cv2.putText(
                annotated_frame,
                f"Time: {timestamp:.1f}s",
                (15, 60),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 255),
                2
            )

            if first_pair is None:
                first_pair = (f"Frame at {timestamp:.2f}s", jpeg_bytes(frame), jpeg_bytes(annotated_frame))
            if len(evidence) < 12 and (new_track or (boxes is not None and len(boxes) and not evidence)):
                evidence.append((f"Frame at {timestamp:.2f}s", jpeg_bytes(frame), jpeg_bytes(annotated_frame)))
            writer.write(annotated_frame)

            processed_frames += 1

            progress(
                min(timestamp / duration, 0.99),
                desc=(
                    f"Processing Video: "
                    f"{timestamp:.1f}/{duration:.1f} seconds"
                )
            )

    finally:

        cap.release()

        writer.release()

    if processed_frames == 0:

        raise ValueError("No video frames processed.")

    # =================================================
    # 10. CONVERT VIDEO FOR BROWSER PLAYBACK
    # =================================================

    progress(0.99, desc="Preparing output video...")

    conversion = subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-i", str(raw_video),
            "-c:v", "libx264",
            "-preset", "fast",
            "-pix_fmt", "yuv420p",
            "-movflags", "+faststart",
            str(output_video)
        ],
        capture_output=True
    )

    if conversion.returncode != 0:

        raise ValueError("Video conversion failed.")

    raw_video.unlink(missing_ok=True)

    # =================================================
    # 11. VIDEO ANALYSIS SUMMARY
    # =================================================

    summary = f"""
## Video Analysis Summary

| Parameter | Result |
|---|---:|
| Video Duration | {duration:.2f} seconds |
| Original FPS | {fps:.2f} |
| Processing FPS | {output_fps:.2f} |
| Original Frames | {total_frames} |
| Processed Frames | {processed_frames} |
| Frame-level Detections | {total_frame_detections} |
| Tracked Damage Objects | {len(tracked_damage)} |

### Damage Classification

| Damage Type | Tracked Count |
|---|---:|
"""

    for damage in model.names.values():

        summary += (
            f"| {damage} | "
            f"{total_counts.get(damage, 0)} |\n"
        )

    summary += (
        "\n*Tracking counts are estimates. "
        "Some detections may not receive tracking IDs.*"
    )

    # Video damage report

    report = "VIDEO ROAD DAMAGE ANALYSIS REPORT\n"

    report += "=" * 50 + "\n\n"

    report += (
        f"Video Duration: {duration:.2f} seconds\n"
        f"Original FPS: {fps:.2f}\n"
        f"Processing FPS: {output_fps:.2f}\n"
        f"Total Frames: {total_frames}\n"
        f"Processed Frames: {processed_frames}\n"
        f"Frame-level Detections: {total_frame_detections}\n"
        f"Tracked Damage Objects: {len(tracked_damage)}\n\n"
    )

    for damage in model.names.values():

        report += (
            f"{damage}: "
            f"{total_counts.get(damage, 0)}\n"
        )

    report += "\nINDIVIDUAL TRACKING RECORDS\n"

    for record in detection_records:

        report += (
            f"\nTrack ID: {record['Track ID']}\n"
            f"Time: {record['Time (Seconds)']} seconds\n"
            f"Damage: {record['Damage Type']}\n"
            f"Confidence: {record['Confidence (%)']}%\n"
        )

    report += (
        "\nTracking counts are estimates. "
        "The same defect may be counted again "
        "if its tracking ID changes. "
        "Untracked detections are not included "
        "in the tracked damage counts."
    )

    repair_report = create_repair_report(total_counts)

    # =================================================
    # 12. SAVE VIDEO REPORTS
    # =================================================

    (work_dir / "video_damage_report.txt").write_text(
        report,
        encoding="utf-8"
    )

    (work_dir / "video_repair_report.txt").write_text(
        repair_report,
        encoding="utf-8"
    )

    columns = [
        "Track ID",
        "Time (Seconds)",
        "Damage Type",
        "Confidence (%)",
        "Repair Method",
        "Repair Material",
        "Recommendation"
    ]

    df = pd.DataFrame(
        detection_records,
        columns=columns
    )

    df.to_csv(
        work_dir / "video_damage_report.csv",
        index=False
    )

    # Create downloadable video ZIP

    result_zip = shutil.make_archive(
        str(work_dir) + "_Video_Results",
        "zip",
        str(work_dir)
    )

    progress(1, desc="Video Analysis Completed!")

    return (
        summary,
        str(output_video),
        report,
        repair_report,
        df,
        result_zip,
        evidence or ([first_pair] if first_pair else [])
    )


# =====================================================
# 13. CREATE PROFESSIONAL WEBSITE
# =====================================================



def jpeg_bytes(frame, max_side=1200):
    h, w = frame.shape[:2]
    scale = min(1, max_side / max(h, w))
    if scale < 1:
        frame = cv2.resize(frame, (max(1,int(w*scale)), max(1,int(h*scale))))
    ok, encoded = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
    if not ok:
        raise RuntimeError("Could not encode evidence image")
    return encoded.tobytes()

@st.cache_resource
def sliced_model():
    from sahi import AutoDetectionModel
    return AutoDetectionModel.from_pretrained(model_type="ultralytics", model_path=str(model_path), confidence_threshold=0.15, device=device, image_size=640)

def detect_frame(frame, confidence=0.15, imgsz=960, tiled=False):
    # Caller must hold inference_lock. SAHI is optional, intended for still images.
    if tiled:
        from sahi.predict import get_sliced_prediction
        detector = sliced_model()
        detector.confidence_threshold = confidence
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        prediction = get_sliced_prediction(rgb, detector, slice_height=640, slice_width=640,
                                           overlap_height_ratio=0.25, overlap_width_ratio=0.25,
                                           perform_standard_pred=True, postprocess_type="GREEDYNMM", verbose=0)
        output = frame.copy()
        detections = []
        for obj in prediction.object_prediction_list:
            x1,y1,x2,y2 = map(int,obj.bbox.to_xyxy())
            label, score = obj.category.name, float(obj.score.value)
            detections.append((label, score))
            cv2.rectangle(output,(x1,y1),(x2,y2),(0,220,80),2)
            cv2.putText(output,f"{label} {score:.2f}",(x1,max(15,y1-5)),cv2.FONT_HERSHEY_SIMPLEX,0.5,(0,220,80),2)
        return output, detections
    result = model.predict(source=frame, conf=confidence, imgsz=imgsz, device=device, verbose=False)[0]
    detections = [(result.names[int(c)], float(s)) for c,s in zip(result.boxes.cls.tolist(),result.boxes.conf.tolist())]
    return result.plot(labels=True, conf=True, line_width=2), detections

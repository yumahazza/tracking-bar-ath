import cv2
import supervision as sv
from ultralytics import YOLO

# 1. Load model YOLO11 Medium
model = YOLO("yolo11m.pt")

# 2. Path video input & output
SOURCE_VIDEO = "data/clips/BAR-ATH_tactical - Trim.mp4"
TARGET_VIDEO = "output/videos/output_fase1_tracking.mp4"

# 3. Setup Annotator (Elips di kaki + Label ID)
ellipse_annotator = sv.EllipseAnnotator(
    color=sv.Color.from_hex("#00BFFF"),
    thickness=2
)
label_annotator = sv.LabelAnnotator(
    color=sv.Color.from_hex("#00BFFF"),
    text_color=sv.Color.from_hex("#000000"),
    text_position=sv.Position.BOTTOM_CENTER
)

video_info = sv.VideoInfo.from_video_path(SOURCE_VIDEO)

# 4. Proses frame-by-frame pakai ByteTrack bawaan YOLO
with sv.VideoSink(TARGET_VIDEO, video_info) as sink:
    frame_generator = sv.get_video_frames_generator(SOURCE_VIDEO)
    
    for frame in frame_generator:
        # Deteksi + Tracking sekaligus (classes=[0] = hanya 'person')
        results = model.track(
            frame,
            conf=0.3,
            imgsz=1280,
            classes=[0],
            persist=True,
            tracker="bytetrack.yaml",
            verbose=False
        )[0]
        
        detections = sv.Detections.from_ultralytics(results)
        annotated_frame = frame.copy()
        
        # Cek kalau ada pemain yang terdeteksi & punya ID
        if detections.tracker_id is not None:
            labels = [f"#{tracker_id}" for tracker_id in detections.tracker_id]
            annotated_frame = ellipse_annotator.annotate(
                scene=annotated_frame, detections=detections
            )
            annotated_frame = label_annotator.annotate(
                scene=annotated_frame, detections=detections, labels=labels
            )
        
        sink.write_frame(annotated_frame)

print("Selesai! Cek file:", TARGET_VIDEO)
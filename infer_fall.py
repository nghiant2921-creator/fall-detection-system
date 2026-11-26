import sys
import json
import torch
from pathlib import Path
from ultralytics import YOLO

BASE_DIR = Path(__file__).resolve().parent

def find_fall_weights():
    # Ưu tiên trọng số đã train trong repo fall-detection-system
    pt_files = [p for p in BASE_DIR.rglob("*.pt") if "yolo11n" not in p.name]
    if pt_files:
        return max(pt_files, key=lambda p: p.stat().st_mtime)
    # Fallback sang mô hình pose nhẹ nếu đang test trên máy văn phòng
    return BASE_DIR / "yolo11n-pose.pt"

def main():
    if len(sys.argv) < 2:
        print(json.dumps({"error": "Thiếu đường dẫn ảnh hoặc video dáng đi"}))
        sys.exit(1)

    media_path = Path(sys.argv[1])
    weights_path = find_fall_weights()
    has_gpu = torch.cuda.is_available()
    device = 0 if has_gpu else "cpu"

    model = YOLO(str(weights_path))
    # Trên CPU văn phòng bỏ qua mỗi 5 khung hình video để tránh quá tải
    stride = 1 if has_gpu else 5
    results = model.predict(
        source=str(media_path),
        conf=0.35,
        device=device,
        vid_stride=stride,
        verbose=False
    )

    events = []
    fall_detected = False

    for frame_idx, r in enumerate(results):
        if r.boxes is None:
            continue
        for box in r.boxes:
            cls_id = int(box.cls[0])
            label = model.names.get(cls_id, str(cls_id))
            conf = round(float(box.conf[0]), 4)
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            aspect_ratio = round((x2 - x1) / max((y2 - y1), 1.0), 2)

            # Nhận diện té ngã theo nhãn model hoặc tỷ lệ khung hình nằm ngang (width > 1.3 * height)
            is_fall = ("fall" in label.lower()) or (label.lower() == "person" and aspect_ratio > 1.35)
            if is_fall:
                fall_detected = True

            events.append({
                "frame": frame_idx * stride,
                "label": "fall" if is_fall else label,
                "confidence": conf,
                "aspect_ratio": aspect_ratio
            })

    status = "FALL_DETECTED" if fall_detected else ("ACTIVITY_LOGGED" if events else "NO_SUBJECT")

    print(json.dumps({
        "component": "fall_detection",
        "status": status,
        "device": str(device),
        "weights": weights_path.name,
        "total_events": len(events),
        "events": events[:20]  # Giới hạn 20 sự kiện tiêu biểu để tối ưu token gửi Gemini
    }, ensure_ascii=False))

if __name__ == "__main__":
    main()
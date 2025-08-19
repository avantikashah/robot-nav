from ultralytics import YOLO

model = YOLO("yolov8n.pt")  # You can switch to yolov8s.pt if needed

def detect_objects(image):
    results = model(image)
    boxes = results[0].boxes.xyxy.cpu().numpy()  # (N, 4)
    labels = results[0].names
    classes = results[0].boxes.cls.cpu().numpy().astype(int)  # class IDs

    label_texts = [labels[i] for i in classes]
    return boxes, label_texts



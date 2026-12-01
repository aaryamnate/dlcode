# ## Experiment 4: Real-time object detection with YOLO (vehicles, pedestrians, traffic signs)
# Uses Ultralytics YOLOv8 pretrained on COCO. COCO covers: person, bicycle, car, motorcycle,
# bus, truck, traffic light, stop sign. (For other traffic signs, fine-tune on a dataset
# such as GTSDB / Roboflow traffic-sign sets - see the training snippet at the bottom.)


# Run once in terminal: pip install ultralytics


from ultralytics import YOLO
import cv2
from IPython.display import Video, display
try:
    from google.colab.patches import cv2_imshow
except ImportError:          # running locally
    def cv2_imshow(img):
        cv2.imshow('result', img); cv2.waitKey(0); cv2.destroyAllWindows()

model = YOLO("yolov8n.pt")
# COCO class ids: 0 person, 1 bicycle, 2 car, 3 motorcycle, 5 bus, 7 truck, 9 traffic light, 11 stop sign
CLASSES = [0, 1, 2, 3, 5, 7, 9, 11]

# ---- (A) Single image ----
IMAGE_PATH = "road.jpg"            # upload a road image
res = model.predict(IMAGE_PATH, classes=CLASSES, conf=0.35)[0]
cv2_imshow(res.plot())
for b in res.boxes:
    print(model.names[int(b.cls)], f"{float(b.conf):.2f}")

# ---- (B) Video (frame-by-frame, with FPS) ----
import time
VIDEO_IN, VIDEO_OUT = "traffic.mp4", "traffic_out.mp4"    # upload a traffic video
cap = cv2.VideoCapture(VIDEO_IN)
w, h = int(cap.get(3)), int(cap.get(4))
fps_in = cap.get(cv2.CAP_PROP_FPS) or 25
writer = cv2.VideoWriter(VIDEO_OUT, cv2.VideoWriter_fourcc(*"mp4v"), fps_in, (w, h))
frames, t0 = 0, time.time()
while cap.isOpened():
    ok, frame = cap.read()
    if not ok: break
    r = model.predict(frame, classes=CLASSES, conf=0.35, verbose=False)[0]
    out = r.plot()
    frames += 1
    cv2.putText(out, f"FPS: {frames / (time.time() - t0):.1f}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    writer.write(out)
cap.release(); writer.release()
print(f"Processed {frames} frames, avg FPS = {frames / (time.time() - t0):.1f}")
# To play in Colab, convert codec first:  !ffmpeg -y -i traffic_out.mp4 -vcodec libx264 out_h264.mp4
# display(Video("out_h264.mp4", embed=True))

# ---- (C) Optional: fine-tune on a custom traffic-sign dataset (data.yaml from Roboflow/GTSDB) ----
# model.train(data="data.yaml", epochs=30, imgsz=640)
# metrics = model.val();  print(metrics.box.map50)

# ---- (D) Live webcam (run on local machine, not Colab) ----
# cap = cv2.VideoCapture(0)
# while True:
#     ok, frame = cap.read()
#     if not ok: break
#     cv2.imshow("YOLO", model.predict(frame, classes=CLASSES, verbose=False)[0].plot())
#     if cv2.waitKey(1) & 0xFF == ord("q"): break
# cap.release(); cv2.destroyAllWindows()

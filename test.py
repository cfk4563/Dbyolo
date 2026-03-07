from ultralytics import YOLO
import os

if __name__ == '__main__':

    model = [
        "sccyolo_yolov5",
        "sccyolo_yolov8",
        "sccyolo_yolov10",
        "sccyolo_yolov11",
        "sccyolo_yolov12",
        "sccyolo3",
        "sccyolo4_1_AaN",
        "sccyolo4_1_BiFPN",
        "sccyolo4_1_CaC",
        "sccyolo4_1_DFM",
        "sccyolo4_1_MDFM",
        "sccyolo4_1_TFAM",
        "sccyolo4_2_noAttention",
        "sccyolo4_2_noGamma",
             ]

    dir = r"/home/chenfk/chenfk/dbyolo/Dbyolo/runs/detect"

    for name in model:
        file = os.path.join(dir, name, r"weights/best.pt")
        model = YOLO(file)
        model.val(data="LROC.yaml", split="test", epochs=200, imgsz= 640)
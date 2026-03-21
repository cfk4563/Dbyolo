import sys
import os

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from ultralytics import YOLO


# if __name__ == '__main__':

#     model = YOLO("sccyolo4.yaml")
#     results = model.train(data="LROC.yaml",epochs=200, batch=16, imgsz=640, pretrained=False)

# from ultralytics import YOLO


if __name__ == '__main__':
    yaml = [
        "sccyolo_yolov5.yaml",
        "sccyolo_yolov8.yaml",
        "sccyolo_yolov10.yaml",
        "sccyolo_yolov11.yaml",
        "sccyolo_yolov12.yaml",
        "sccyolo4_6_ghostnet.yaml",
        "sccyolo4_6_lcnet.yaml",

        # "sccyolo3.yaml",
        # "sccyolo4_1_AaN.yaml",
        # "sccyolo4_1_BiFPN.yaml",
        # "sccyolo4_1_CaC.yaml",
        # "sccyolo4_1_DFM.yaml",
        # "sccyolo4_1_MDFM.yaml",
        # "sccyolo4_1_TFAM.yaml",
        # "sccyolo4_2_noAttention.yaml",
        # "sccyolo4_2_noGamma.yaml",
        # "sccyolo4_2_onlyAttention.yaml",
        # "sccyolo4_2_onlyresnet.yaml",
        # "sccyolo4_3_noFocus.yaml",
        # "sccyolo4_3_noWavefusion.yaml",
        # "sccyolo4_3_noWavefusionFocus.yaml",
        # "sccyolo4_4_wf_noattn.yaml",
        # "sccyolo4_4_wf_noAttnCat.yaml",
        # "sccyolo4_4_wf_noCat.yaml",
        # "sccyolo3_nochunk.yaml",

        "sccyolo4.yaml",
        "sccyolo4_5_adown.yaml",
        "sccyolo4_5_conv.yaml",
        "sccyolo4_5_DWconv.yaml",
        "sccyolo4_5_Focus.yaml",
        "sccyolo4_5_HWD.yaml",
        "sccyolo4_5_scdown.yaml",
    ]
    for item in yaml:
        model = YOLO(item)
        name = item.split(".")[0]
        results = model.train(data="ODPLCD.yaml",
                              epochs=200,
                              batch=8,
                              imgsz=640,
                              pretrained=False,
                              workers=4,
                              name =name)

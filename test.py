from ultralytics import YOLO
import os
import torch
from thop import profile
import pandas as pd


if __name__ == '__main__':

    model = [
        # "sccyolo_yolov5.yaml",
        # "sccyolo_yolov8.yaml",
        # "sccyolo_yolov10.yaml",
        # "sccyolo_yolov11.yaml",
        # "sccyolo_yolov12.yaml",
        # "sccyolo4_6_ghostnet.yaml",
        # "sccyolo4_6_lcnet.yaml",
        # "sccyolo4_6_tinynet.yaml",

        # "sccyolo3.yaml",
        # "sccyolo3_nochunk.yaml",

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
        
        "sccyolo4_5_adown.yaml",
        "sccyolo4_5_conv.yaml",
        "sccyolo4_5_DWconv.yaml",
        "sccyolo4_5_Focus.yaml",
        "sccyolo4_5_HWD.yaml",
        "sccyolo4_5_scdown.yaml",

        # "sccyolo4.yaml",
    ]

    dir = r"/home/chenfk/chenfk/dbyolo/Dbyolo/runs/detect"

    for name in model:
        name =  name.split(".")[0]
        print(name)
        save_name = "val_" + name 
        # csv = os.path.join(dir, name, r"results.csv")
        # df = pd.read_csv(csv)
        # target_col = 'metrics/mAP50(B)'
        # required_cols = ['metrics/precision(B)','metrics/recall(B)','metrics/mAP50(B)','metrics/mAP50-95(B)']
        # max_map50_idx = df[target_col].idxmax()
        # best_row = df.loc[max_map50_idx, required_cols]
        # print(best_row)
        


        weight = os.path.join(dir, name, r"weights/best.pt")
        
        state_dict = torch.load(weight)
        m = state_dict['model'].to("cuda")
        m.eval()
        x = torch.randn(1, 3, 640, 640).half().to("cuda")
        flops, params = profile(m, inputs=([x,x],),verbose=False)
        print(f"GFLOPs: {flops / 1e9:.2f}")

        model = YOLO(weight)
        model.val(data="LROC.yaml", split="test", imgsz=640,name=save_name)
        print("\n")
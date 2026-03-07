import torch
import torch.nn as nn
import timm

class Backbone(nn.Module):
    def __init__(self, model_name='lcnet_050'):
        super(Backbone,self).__init__()
        self.model = timm.create_model(
            model_name, 
            pretrained=False, 
            features_only=True, 
        )
        self.channels = self.model.feature_info.channels()
        
    def forward(self, x):
        return self.model(x)


if __name__ == "__main__":
# 实例化 1.2M 左右的版本
    for name in ["tinynet_c","ghostnet_100","lcnet_100"]:
        model = Backbone(name) #tinynet_c,ghostnet_100,lcnet_100

        print(model.channels)
        # params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        # print(f"可训练参数量: {params / 1e6:.6f}M")
        # x = torch.randn(1, 3, 640, 640)
        # features = model(x)
        # for i, f in enumerate(features):
        #     print(f"Level {i} shape: {f.shape}")

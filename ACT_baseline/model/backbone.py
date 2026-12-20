# 骨干网络：用于提取基础特征
# 负责从原始输入中提取基础特征的主干神经网络
# 这里具体使用的是ResNet18

import torch
import torch.nn as nn

from torchvision.models import resnet18, ResNet18_Weights
from torchvision.ops import FrozenBatchNorm2d

from .position_encoding import PositionEmbeddingSine

"""
原始图像 (B,3,480,640)
          ↓
       ResNet18
          ↓
视觉特征 (B,512,15,20)
          │
          ├────→ PositionEmbeddingSine
          │              ↓
          │       (1,512,15,20)
          ↓              ↓
         Transformer Encoder
"""
class Backbone(nn.Module):
    def __init__(self,
                 d_model:int=512,
                 pretrained:bool=True
    )->None:
        super(Backbone,self).__init__()
        if pretrained:
            weights = ResNet18_Weights.DEFAULT
        else:
            weights = None
        backbone = resnet18(weights=weights,norm_layer=FrozenBatchNorm2d)
        layers = list(backbone.children())

        # 切片ResNet中的网络层，去掉后面两层（这两层会导致空间信息的损失）
        self.body = nn.Sequential(*layers[:-2])

        self.position_embedding = PositionEmbeddingSine(num_pos_feats=d_model//2)
        # 输出通道数
        self.num_channels = 512

    def forward(self,x:torch.Tensor)->tuple[torch.Tensor,torch.Tensor]:
        # 输入特征输入骨干网络后输出 features
        features = self.body(x)
        # 进入二维正弦位置编码，to(features.dtype)是为了对齐两个变量的类型，防止报错
        pos = self.position_embedding(features).to(features.dtype)
        return features,pos





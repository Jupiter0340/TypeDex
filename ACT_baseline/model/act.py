import torch
import torch.nn as nn

from .backbone import Backbone
from .cvae import CVAEEncoder
from .transformer import Transformer



class ACT(nn.Module):
    """根据当前图像和关节状态，预测从当前时刻开始的动作块。"""

    def __init__(
        self,
        state_dim: int = 14,
        action_dim: int = 14,
        d_model: int = 512,
        latent_dim: int = 32,
        chunk_size: int = 100,
        num_heads: int = 8,
        num_encoder_layers: int = 4,
        num_decoder_layers: int = 7,
        dim_feedforward: int = 3200,
        dropout: float = 0.1,
        pretrained: bool = True,
    ) -> None:
        super().__init__()
        if d_model <= 0 or d_model % 4 != 0:
            raise ValueError("二维位置编码的两个轴各需偶数个通道，d_model 必须为 4 的正整数倍")
        if num_heads <= 0 or d_model % num_heads != 0:
            raise ValueError("num_heads 必须为正数，且能整除 d_model")
        if min(chunk_size, num_encoder_layers, num_decoder_layers) <= 0:
            raise ValueError("动作块长度、编码器层数和解码器层数必须为正数")

        self.d_model = d_model
        self.latent_dim = latent_dim
        self.chunk_size = chunk_size

        # 保留视觉特征的空间位置，用 1×1 卷积将通道数映射到 d_model。
        self.backbone = Backbone(d_model=d_model, pretrained=pretrained)
        self.input_proj = nn.Conv2d(self.backbone.num_channels, d_model, kernel_size=1)

        # 训练时用当前关节状态和专家动作块推断隐变量分布。
        self.cvae_encoder = CVAEEncoder(
            state_dim=state_dim,
            action_dim=action_dim,
            d_model=d_model,
            latent_dim=latent_dim,
            chunk_size=chunk_size,
            num_heads=num_heads,
            num_layers=num_encoder_layers,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
        )

        # 策略编码器按 [隐变量, 关节状态, 视觉特征] 的顺序接收输入。
        self.latent_proj = nn.Linear(latent_dim, d_model)
        self.qpos_proj = nn.Linear(state_dim, d_model)
        self.additional_pos_embed = nn.Embedding(2, d_model)

        # 每个动作时间步对应一个可学习的查询，所有时间步并行解码。
        self.query_embed = nn.Embedding(chunk_size, d_model)
        self.transformer = Transformer(
            d_model=d_model,
            num_heads=num_heads,
            num_encoder_layers=num_encoder_layers,
            num_decoder_layers=num_decoder_layers,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            return_intermediate_dec=True,
        )

        # 每个时间步共用同一预测头，(B, K, d_model) -> (B, K, action_dim)。
        self.action_head = nn.Linear(d_model, action_dim)

    def forward(self,
                qpos:torch.Tensor,
                image:torch.Tensor,
                actions:torch.Tensor | None=None,
                is_pad: torch.Tensor | None=None
    ):
        """

        :param qpos: 当前关节位置
        :param image: 当前相机图像
        :param actions: 专家动作序列
        :param is_pad: 动作填充掩码
        :return:
        """
        batch_size = qpos.size(0)
        # 区分是训练还是推理
        if actions is not None:
            # 训练分支
            if is_pad is None:
                raise ValueError("is_pad 不存在")
            mu,logvar = self.cvae_encoder(qpos,actions,is_pad)
            # 获得隐变量
            z = self.cvae_encoder.reparameterize(mu,logvar)
        else:
            # 推理时使用标准正态先验分布的均值，即全零向量
            mu,logvar = None,None
            # 创建和qpos相同的全零张量，同时无需手动指定设备（cpu or cuda）
            z = qpos.new_zeros((batch_size, self.latent_dim))

        # 特征投影
        latent_input = self.latent_proj(z)
        proprio_input = self.qpos_proj(qpos)

        # 提取视觉特征(这里只取出了顶部的摄像头）
        features,pos = self.backbone(image[:,0])

        src = self.input_proj(features)

        # 输入到transformer中
        hs = self.transformer(src,self.query_embed.weight,pos,latent_input,proprio_input,self.additional_pos_embed.weight,None)
        pred_actions = self.action_head(hs[-1])

        return pred_actions,mu,logvar






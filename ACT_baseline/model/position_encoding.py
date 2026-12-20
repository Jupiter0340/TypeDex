import math

import torch
import torch.nn as nn


def get_sinusoid_encoding_table(num_positions: int, d_model: int) -> torch.Tensor:
    """生成形状为 (1, num_positions, d_model) 的 float32 一维正弦位置编码。

    ACT 的 CVAE 编码器按 [CLS]、当前关节状态、动作序列排列输入，
    因此 num_positions 等于动作块长度加 2。d_model 为正偶数。
    :param num_positions: 需要编码的位置数量
    :param d_model: 每个位置的特征维度，也就是输入维度
        """
    if num_positions <= 0:
        raise ValueError("num_positions 必须大于 0")
    if d_model <= 0 or d_model % 2 != 0:
        raise ValueError("d_model 必须为正偶数，以便正弦和余弦成对编码")

    # 相邻的偶数列和奇数列共用一个频率，只需计算 d_model / 2 个频率。
    position = torch.arange(num_positions, dtype=torch.float32).unsqueeze(1)
    even_dims = torch.arange(0, d_model, 2, dtype=torch.float32)
    # 计算频率系数
    div_term = torch.exp(-even_dims * math.log(10000.0) / d_model)

    # 每一行对应一个位置，广播后得到该位置在所有频率上的相位角。
    angles = position * div_term
    pe = torch.zeros(num_positions, d_model, dtype=torch.float32)
    pe[:, 0::2] = torch.sin(angles)
    pe[:, 1::2] = torch.cos(angles)

    # 保留大小为 1 的批次维度，让同一张编码表可用于不同批次大小。
    return pe.unsqueeze(0)


class PositionEmbeddingSine(nn.Module):
    """为同一批次中尺寸相同的图像特征生成共享的二维正弦位置编码。

    num_pos_feats 是单个坐标轴占用的通道数，两个轴合计占用 d_model 个通道。
    temperature 控制频率分布，normalize 开启时将每个轴的坐标缩放到指定尺度。
    """

    def __init__(
        self,
        num_pos_feats: int = 256,
        temperature: float = 10000.0,
        normalize: bool = True,
        scale: float = 2 * math.pi,
    ) -> None:
        super().__init__()
        if num_pos_feats <= 0 or num_pos_feats % 2 != 0:
            raise ValueError("每个轴的通道数 num_pos_feats 必须为正偶数")
        if temperature <= 0:
            raise ValueError("temperature 必须大于 0")

        self.num_pos_feats = num_pos_feats
        self.temperature = temperature
        self.normalize = normalize
        self.scale = scale

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """输入特征图 (B, C, H, W)，返回 float32 编码 (1, 2 * num_pos_feats, H, W)。"""
        if x.ndim != 4:
            raise ValueError("图像特征必须具有 (B, C, H, W) 四个维度")
        height, width = x.shape[-2:]

        # 固定尺寸图像的所有位置都有效。沿行和列累加，坐标从 1 开始。
        grid = torch.ones((1, height, width), dtype=torch.float32, device=x.device)
        y_embed = grid.cumsum(dim=1)
        x_embed = grid.cumsum(dim=2)

        # 两个轴分别按高度和宽度归一化，使非方形特征图也能覆盖相同的相位范围。
        if self.normalize:
            eps = 1e-6
            y_embed = y_embed / (height + eps) * self.scale
            x_embed = x_embed / (width + eps) * self.scale

        # 每对正弦、余弦共享一个频率。两个轴共用这组频率，只改变输入坐标。
        even_dims = torch.arange(0, self.num_pos_feats, 2, dtype=torch.float32, device=x.device)
        div_term = torch.exp(-even_dims * math.log(self.temperature) / self.num_pos_feats)
        y_angles = y_embed.unsqueeze(-1) * div_term
        x_angles = x_embed.unsqueeze(-1) * div_term

        # 将每个频率的 sin 和 cos 相邻排列，单轴形状变为 (1, H, W, num_pos_feats)。
        pos_y = torch.stack((y_angles.sin(), y_angles.cos()), dim=-1).flatten(3)
        pos_x = torch.stack((x_angles.sin(), x_angles.cos()), dim=-1).flatten(3)

        # ACT 先拼行编码再拼列编码。批次维由 Transformer.forward 统一扩展。
        pos = torch.cat((pos_y, pos_x), dim=-1)
        return pos.permute(0, 3, 1, 2)

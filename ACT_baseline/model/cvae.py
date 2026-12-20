import torch
import torch.nn as nn

from .transformer import TransformerEncoderLayer,TransformerEncoder
from .position_encoding import get_sinusoid_encoding_table

class CVAEEncoder(nn.Module):
    def __init__(self,
                 state_dim:int=14,
                 action_dim:int=14,
                 d_model:int=512,
                 latent_dim:int=32,
                 chunk_size:int=100,
                 num_heads:int=8,
                 num_layers:int=4,
                 dim_feedforward:int=3200,
                 dropout:float=0.1
    ):
        super(CVAEEncoder,self).__init__()
        self.cls_embed = nn.Embedding(1,d_model)
        self.qpos_proj = nn.Linear(state_dim,d_model)
        self.action_proj = nn.Linear(action_dim,d_model)
        encoder_layer = TransformerEncoderLayer(d_model=d_model,num_heads=num_heads,dim_feedforward=dim_feedforward,dropout=dropout)
        self.encoder = TransformerEncoder(encoder_layer=encoder_layer,num_layers=num_layers)
        self.latent_proj = nn.Linear(d_model,latent_dim*2)
        self.latent_dim = latent_dim
        # 注册固定位置编码
        self.register_buffer('pos_table',get_sinusoid_encoding_table(chunk_size+2,d_model))

    def forward(self,
                qpos:torch.Tensor,
                action:torch.Tensor,
                is_pad:torch.Tensor
    )->tuple[torch.Tensor,torch.Tensor]:
        qpos_embed = self.qpos_proj(qpos).unsqueeze(1)
        action_embed = self.action_proj(action)
        cls_embed = self.cls_embed.weight.unsqueeze(0).expand(qpos_embed.shape[0],-1,-1)

        encoder_input = torch.cat((cls_embed,qpos_embed,action_embed),dim=1)
        device = is_pad.device
        encoder_mask = torch.cat([torch.zeros(qpos_embed.shape[0],2,dtype=bool,device=device),is_pad],dim=-1)
        # cvae编码器输出
        encoder_output = self.encoder(encoder_input,encoder_mask,self.pos_table)
        latent_info = self.latent_proj(encoder_output[:,0,:])
        # 把最后的输出维度拆分成两份：均值和对数方差（为什么用对数，因为方差是>0的，对数方差可以小于零，这样方便反向传播）
        mu,logvar = torch.chunk(latent_info,2,dim=-1)

        return mu,logvar

    def reparameterize(self,mu:torch.Tensor,logvar:torch.Tensor)->torch.Tensor:
        """重参数化采样：把均值和方差带入标准正态分布中"""
        std = torch.exp(0.5*logvar)  
        eps = torch.randn_like(std)
        z = mu+std*eps

        return z

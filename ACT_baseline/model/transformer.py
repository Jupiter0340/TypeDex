import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import copy


class MultiHeadAttention(nn.Module):
    def __init__(self,d_model=512,num_heads=8,dropout=0.1):
        super(MultiHeadAttention, self).__init__()
        # d_model:输入特征维度
        # num_heads:注意力头数量
        # head_dim:单头注意力维度
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        # 初始化神经网络
        self.q_proj = nn.Linear(d_model,d_model)
        self.k_proj = nn.Linear(d_model,d_model)
        self.v_proj = nn.Linear(d_model,d_model)
        self.out_proj = nn.Linear(d_model,d_model)
        # 随机失活层
        self.dropout = nn.Dropout(dropout)

    def forward(self,query,key,value,key_padding_mask: torch.Tensor | None = None):

        batch_size = query.size(0)
        query_len = query.size(1)
        key_len = key.size(1)

        q = self.q_proj(query)
        k = self.k_proj(key)
        v = self.v_proj(value)

        # 拆分注意力头
        # batch_size len num_heads input_dim
        q = q.reshape(batch_size,query_len,self.num_heads,self.head_dim).transpose(1,2)
        k = k.reshape(batch_size,key_len,self.num_heads,self.head_dim).transpose(1,2)
        v = v.reshape(batch_size,key_len,self.num_heads,self.head_dim).transpose(1,2)

        # 除以单个注意力头中key向量的特征维度的平方根，防止点积的结果过大
        attn_scores = (q@k.transpose(-2,-1))/math.sqrt(self.head_dim)

        if key_padding_mask is not None:
            key_padding_mask = key_padding_mask.unsqueeze(1).unsqueeze(2)
            attn_scores = attn_scores.masked_fill(key_padding_mask,float('-inf'))
        attn_weights = F.softmax(attn_scores,dim=-1)
        attn_weights = self.dropout(attn_weights)

        attn_output = attn_weights@v
        # 将多头注意力拼接后,经过一个网络，输出总的注意力
        output = self.out_proj(attn_output.transpose(1,2).reshape(batch_size,query_len,self.d_model))

        return output

"""
TransformerEncoderLayer
                输入 X
                  │
          ┌───────┴────────┐
          ↓                │
   MultiHeadAttention      │
          ↓                │
       Dropout1             │
          ↓                │
         Add ←─────────────┘
          ↓
       LayerNorm1
          │
          ├────────────────┐
          ↓                │
        Linear1             │
          ↓                │
         ReLU              │
          ↓                │
        Dropout            │
          ↓                │
        Linear2             │
          ↓                │
        Dropout2            │
          ↓                │
         Add ←─────────────┘
          ↓
       LayerNorm2
          ↓
         输出
"""
class TransformerEncoderLayer(nn.Module):
    def __init__(self,
                 d_model:int,
                 num_heads:int,
                 dim_feedforward:int,
                 dropout:float=0.1
        )->None:
        super(TransformerEncoderLayer, self).__init__()
        self.self_attn = MultiHeadAttention(d_model=d_model,num_heads=num_heads,dropout=dropout)
        self.linear1 = nn.Linear(d_model,dim_feedforward)
        self.linear2 = nn.Linear(dim_feedforward,d_model)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.activation = nn.ReLU()

    def forward(
        self,
        src: torch.Tensor,
        src_key_padding_mask: torch.Tensor | None = None,
        pos: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """输入和输出均为 (B, L, D)，掩码 (B, L) 中 True 表示填充位置。"""
        # 位置编码只参与查询和匹配，保留原始特征作为 Value。
        q = k = src if pos is None else src + pos
        attn_output = self.self_attn(q, k, value=src, key_padding_mask=src_key_padding_mask)
        src = self.norm1(src + self.dropout1(attn_output))

        # 保留第一次归一化后的特征，供前馈网络的残差连接使用。
        ffn_output = self.activation(self.linear1(src))
        ffn_output = self.linear2(self.dropout(ffn_output))
        return self.norm2(src + self.dropout2(ffn_output))


class TransformerDecoderLayer(nn.Module):
    def __init__(self,d_model:int,num_heads:int,dim_feedforward:int,dropout:float=0.1)->None:
        super(TransformerDecoderLayer, self).__init__()

        self.self_attn = MultiHeadAttention(d_model=d_model,num_heads=num_heads,dropout=dropout)
        self.cross_attn = MultiHeadAttention(d_model=d_model,num_heads=num_heads,dropout=dropout)
        self.linear1 = nn.Linear(d_model,dim_feedforward)
        self.linear2 = nn.Linear(dim_feedforward,d_model)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        # FFN
        self.dropout = nn.Dropout(dropout)
        # self_attn
        self.dropout1 = nn.Dropout(dropout)
        # cross_attn
        self.dropout2 = nn.Dropout(dropout)
        # FFN
        self.dropout3 = nn.Dropout(dropout)
        self.activation = nn.ReLU()

    def forward(self,
                tgt,
                memory,
                memory_key_padding_mask:torch.Tensor|None=None,
                pos:torch.Tensor|None=None,
                query_pos:torch.Tensor|None=None,):
        """

        :param tgt: 解码器当前动作特征
        :param memory: 策略编码器输出
        :param memory_key_padding_mask: 编码器输出填充掩码
        :param pos: 编码器特征的位置编码
        :param query_pos: 可学习的动作查询位置编码
        :return:
        """
        q = k = v = tgt
        if query_pos is not None:
            q = k = tgt+query_pos
        # 第一次残差连接
        tgt = self.norm1(tgt+self.dropout1(self.self_attn(q,k,v)))
        # 交叉注意力
        q = tgt
        if query_pos is not None:
            q =  tgt+query_pos
        k = memory
        if pos is not None:
            k = pos+memory
        v = memory
        # 第二次残差
        tgt = self.norm2(tgt+self.dropout2(self.cross_attn(q,k,v,memory_key_padding_mask)))

        #前馈神经网络
        ffn_output = self.dropout(self.activation(self.linear1(tgt)))
        ffn_output = self.dropout3(self.linear2(ffn_output))
        tgt = self.norm3(tgt+ffn_output)

        return tgt

class TransformerEncoder(nn.Module):
    def __init__(self,encoder_layer:TransformerEncoderLayer,num_layers:int,norm:nn.Module | None=None)->None:
        super(TransformerEncoder, self).__init__()
        # 深拷贝单层编码器
        self.layers = nn.ModuleList(copy.deepcopy(encoder_layer) for _ in range(num_layers))
        self.norm = norm

    def forward(
        self,
        src: torch.Tensor,
        src_key_padding_mask: torch.Tensor | None = None,
        pos: torch.Tensor | None = None,
    ) -> torch.Tensor:
        output = src
        for current_layer in self.layers:
            output = current_layer(output,src_key_padding_mask,pos)
        if self.norm is not None:
            output = self.norm(output)
        return output

class TransformerDecoder(nn.Module):
    def __init__(self,
                 decoder_layer:TransformerDecoderLayer,
                 num_layers:int,
                 norm:nn.Module | None=None,
        )->None:
        super(TransformerDecoder,self).__init__()
        # 深拷贝单层解码器
        self.layers = nn.ModuleList(copy.deepcopy(decoder_layer) for _ in range(num_layers))
        self.norm = norm


    def forward(
        self,
        tgt,
        memory,
        memory_key_padding_mask: torch.Tensor | None = None,
        pos:torch.Tensor | None = None,
        query_pos:torch.Tensor | None = None,
        return_intermediate:bool = False
    )->torch.Tensor:
        """执行多层解码，并根据需要返回各层的输出。"""
        output = tgt
        intermediate = []

        for current_layer in self.layers:
            output = current_layer(output,memory,memory_key_padding_mask,pos,query_pos)
            # 保存归一化后的中间结果，保留原始 output 供下一层使用
            if return_intermediate:
                layer_output = self.norm(output) if self.norm is not None else output
                intermediate.append(layer_output)
        # 返回所有解码器层的输出
        if return_intermediate:
            return torch.stack(intermediate, dim=0)
        if self.norm is not None:
            output = self.norm(output)
        return output.unsqueeze(0)
"""
图像特征          隐变量特征       关节位置特征
(B,512,15,20)      (B,512)          (B,512)
     │                │                │
   展平                │                │
     ↓                ↓                ↓
(B,300,512)       (B,1,512)        (B,1,512)
     │                │                │
     └────────────────┼────────────────┘
                      ↓
                   特征拼接
                  (B,302,512)
                      ↓
              TransformerEncoder
                      ↓
                    memory
                  (B,302,512)
                      ↓
              TransformerDecoder ← 动作查询
                      ↓
                (7,B,100,512)
"""

class Transformer(nn.Module):
    def __init__(self,
                 d_model:int=512,
                 num_heads:int=8,
                 num_encoder_layers:int=4,
                 num_decoder_layers:int=7,
                 dim_feedforward:int=3200,
                 dropout:float=0.1,
                 return_intermediate_dec:bool=True
                 ):
        super(Transformer, self).__init__()
        encoder_layer = TransformerEncoderLayer(d_model=d_model,num_heads=num_heads,dim_feedforward=dim_feedforward,dropout=dropout)
        self.encoder = TransformerEncoder(encoder_layer,num_encoder_layers)
        decoder_layer = TransformerDecoderLayer(d_model=d_model,num_heads=num_heads,dim_feedforward=dim_feedforward,dropout=dropout)
        decoder_norm = nn.LayerNorm(d_model)
        self.decoder = TransformerDecoder(decoder_layer,num_decoder_layers,decoder_norm)
        self.d_model = d_model
        self.num_heads = num_heads
        self.return_intermediate_dec = return_intermediate_dec
        # 初始化网络权重
        self._reset_parameters()

    def _reset_parameters(self):
        for param in self.parameters():
            if param.dim() > 1:
                nn.init.xavier_uniform_(param)

    def forward(self,src,query_embed,pos_embed,latent_input,proprio_input,additional_pos_embed,mask):
        # 展平视觉特征 src pos_embed
        src = src.flatten(2).transpose(1,2)
        pos_embed = pos_embed.flatten(2).transpose(1,2)

        # 拼接特征 1+1+300 = 302
        # latent_input + proprio_input + src
        additional_input = torch.stack([latent_input,proprio_input],dim=1)
        src = torch.cat([additional_input,src],dim=1)

        # 处理位置编码与动作查询
        batch_size = src.size(0)
        query_embed = query_embed.unsqueeze(0).expand(batch_size,-1,-1)# -1表示对应的维度不变
        additional_pos_embed = additional_pos_embed.unsqueeze(0).expand(batch_size,-1,-1)
        pos_embed = pos_embed.expand(batch_size,-1,-1)
        # 拼接位置编码，保持与 src 相同的排列顺序
        pos_embed = torch.cat([additional_pos_embed,pos_embed],dim=1)

        memory = self.encoder(src,mask,pos_embed)
        tgt = torch.zeros_like(query_embed)

        #
        hs = self.decoder(tgt,memory,mask,pos_embed,query_embed,self.return_intermediate_dec)

        return hs


def test_transformer_forward() -> None:
    """用单摄像头的模拟特征检查完整 Transformer 的输出形状和数值。"""
    torch.manual_seed(42)
    model = Transformer()
    # 调用该函数使得Dropout层停止随机失活，减少随机性的影响
    model.eval()

    batch_size = 2
    chunk_size = 100
    d_model = model.d_model
    # 模拟视觉特征输入
    src = torch.randn(batch_size, d_model, 15, 20)
    # 模拟动作查询
    query_embed = torch.randn(chunk_size, d_model)
    # 模拟图像位置编码
    pos_embed = torch.randn(1, d_model, 15, 20)
    # z
    latent_input = torch.randn(batch_size, d_model)
    # 关节感知输入
    proprio_input = torch.randn(batch_size, d_model)
    # 额外的位置编码
    additional_pos_embed = torch.randn(2, d_model)

    # 所有视觉位置和两个附加位置都有效，无需屏蔽。
    with torch.no_grad():
        hs = model(
            src=src,
            query_embed=query_embed,
            pos_embed=pos_embed,
            latent_input=latent_input,
            proprio_input=proprio_input,
            additional_pos_embed=additional_pos_embed,
            mask=None,
        )

    expected_shape = (7, batch_size, chunk_size, d_model)
    print("Transformer 输出形状", hs.shape)
    print("是否存在 NaN", torch.isnan(hs).any().item())
    # assert:断言
    assert hs.shape == expected_shape, f"预期形状 {expected_shape}，实际形状 {hs.shape}"
    assert torch.isfinite(hs).all().item(), "Transformer 输出含有 NaN 或无穷大"


# 测试
if __name__ == '__main__':
    multihead_attention = MultiHeadAttention(d_model=512,num_heads=8,dropout=0.1)
    x = torch.randn(2,102,512)
    #output = multihead_attention(x,x,x)
    #print(output.shape)
    #print(torch.isnan(output).any())

    # 验证掩码
    query = torch.randn(2,100,512)
    key = torch.randn(2,102,512)
    value = torch.randn(2,102,512)
    multihead_attention.eval()

    mask = torch.zeros(2,102,dtype=torch.bool)
    mask[:,52:] = True
    output = multihead_attention(query,key,value,mask)
    output2 = multihead_attention(query,key[:,:52],value[:,:52])
    is_close = torch.allclose(output,output2,atol=1e-6)
    print(is_close)

    #验证反向传播
    loss = output.square().mean()
    print(loss)
    loss.backward()

    for name,param in multihead_attention.named_parameters():
        if param.grad is not None:
            print(name,param.grad.norm().item())
        #这里打印出来的k_bias接近为0，这是正确的，因为softmax具有平移不变性，QKt决定了他的偏置对于网络没有影响

    test_transformer_forward()


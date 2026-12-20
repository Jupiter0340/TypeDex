import torch
import torch.nn as nn
import torch.nn.functional as F

# 实现act的损失函数
class ACTLoss(nn.Module):
    def __init__(self,kl_weight:float=10.0):
        # kl_weight 就是损失函数公式中的β
        super(ACTLoss,self).__init__()
        self.kl_weight = kl_weight

    def kl_divergence(self,mu,logvar):
        """实现kl散度的计算"""
        kl_loss = -0.5*(1+logvar-mu.pow(2)-torch.exp(logvar)).sum(dim=1).mean()

        return kl_loss

    def forward(self,pred_actions,actions,is_pad,mu,logvar)->dict[str,torch.Tensor]:
        # 逐元素计算l1损失
        all_l1 = F.l1_loss(pred_actions,actions,reduction='none')
        # 构造有效动作掩码
        valid_mask = ~is_pad.unsqueeze(-1)

        l1_loss = (all_l1*valid_mask).mean()
        kl_loss = self.kl_divergence(mu,logvar)

        total_loss = l1_loss + self.kl_weight*kl_loss

        return {
            "loss":total_loss,
            "l1":l1_loss,
            "kl":kl_loss
        }

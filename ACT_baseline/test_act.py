"""ACT 整网测试。在项目根目录运行 python -m ACT_baseline.test_act。"""

import torch
from torch import nn

from ACT_baseline.model.act import ACT
from ACT_baseline.model.loss import ACTLoss


def test_loss() -> None:
    """用可手算的输入检查掩码、KL 归约和损失权重。"""
    criterion = ACTLoss(kl_weight=10.0)
    actions = torch.zeros(1, 100, 14)
    pred = torch.ones_like(actions, requires_grad=True)
    is_pad = torch.arange(100).unsqueeze(0) >= 50
    mu = torch.zeros(1, 32)
    logvar = torch.zeros_like(mu)
    losses = criterion(pred, actions, is_pad, mu, logvar)
    torch.testing.assert_close(losses["l1"], torch.tensor(0.5))
    torch.testing.assert_close(losses["kl"], torch.tensor(0.0))
    torch.testing.assert_close(losses["loss"], torch.tensor(0.5))
    losses["loss"].backward()
    assert torch.count_nonzero(pred.grad[:, 50:]) == 0
    assert torch.count_nonzero(pred.grad[:, :50]) == 50 * 14

    # 只有一个隐变量维度的均值为 1，KL 应为 0.5。
    mu[:, 0] = 1.0
    losses = criterion(pred, actions, is_pad, mu, logvar)
    torch.testing.assert_close(losses["kl"], torch.tensor(0.5))
    torch.testing.assert_close(losses["loss"], torch.tensor(5.5))
    print("损失样例通过，填充位置梯度为 0")


def gradient_norm(module: nn.Module) -> float:
    """按模块合并梯度范数，区分整层零梯度和个别偏置的零梯度。"""
    norms = []
    for name, param in module.named_parameters():
        if param.requires_grad:
            assert param.grad is not None, f"{name} 缺少梯度"
            norms.append(param.grad.norm())
    total = torch.stack(norms).norm()
    assert torch.isfinite(total), "梯度出现 NaN 或 Inf"
    return total.item()


def test_act() -> None:
    """使用单相机模拟输入检查两个前向分支及动作损失的反向传播。"""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(42)
    model = ACT(pretrained=False).to(device)
    criterion = ACTLoss(kl_weight=10.0)
    print("设备", torch.cuda.get_device_name() if device.type == "cuda" else "CPU")
    print("参数量", sum(p.numel() for p in model.parameters()))

    # 同一时刻的关节状态和顶部图像。模拟轨迹末尾仅剩 50 步的动作块。
    qpos = torch.randn(1, 14, device=device)
    image = torch.randn(1, 1, 3, 480, 640, device=device)
    actions = torch.randn(1, 100, 14, device=device)
    actions[:, 50:] = 0
    is_pad = torch.arange(100, device=device).unsqueeze(0) >= 50

    model.train()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    pred, mu, logvar = model(qpos, image, actions, is_pad)
    assert pred.shape == actions.shape
    assert mu.shape == logvar.shape == (1, 32)
    assert all(torch.isfinite(t).all() for t in (pred, mu, logvar))
    losses = criterion(pred, actions, is_pad, mu, logvar)
    assert all(t.ndim == 0 and torch.isfinite(t) for t in losses.values())
    print("训练输出", tuple(pred.shape), {k: v.item() for k, v in losses.items()})
    losses["loss"].backward()
    if device.type == "cuda":
        print(f"前向及反向峰值显存 {torch.cuda.max_memory_allocated() / 2**20:.1f} MiB")

    for name, module in model.named_children():
        norm = gradient_norm(module)
        print(f"{name} 梯度范数 {norm:.6g}")
        assert norm > 0, f"{name} 整体梯度为零"
    # 汇总范数可能掩盖某些层没有训练信号的情况，逐层单独检查。
    decoder_layers = model.transformer.decoder.layers
    decoder_norms = [gradient_norm(layer) for layer in decoder_layers]
    print("各解码层梯度范数", decoder_norms)

    model.eval()
    with torch.no_grad():
        inference, mu, logvar = model(qpos, image)
        assert mu is None and logvar is None
        assert inference.shape == actions.shape and torch.isfinite(inference).all()
        torch.testing.assert_close(inference, model(qpos, image)[0])
        print("推理输出", tuple(inference.shape), "重复推理一致")

    # 默认配置若只使用第一层输出，后续层将收不到动作损失的梯度。
    inactive = [i for i, norm in enumerate(decoder_norms, start=1) if norm == 0]
    assert not inactive, f"以下解码层的梯度为零，请检查动作头取用的层号 {inactive}"


if __name__ == "__main__":
    test_loss()
    test_act()

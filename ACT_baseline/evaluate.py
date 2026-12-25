# 在仿真环境中推理

import torch
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

from ACT_baseline.model.act import ACT
from ACT_baseline.dataset import PROJECT_ROOT, normalize_image
from ACT_baseline.simulation.sim_env import make_sim_env
from ACT_baseline.simulation.constants import EPISODE_LEN,DT
from dm_control.rl import control

# 多回合评估使用的参数和记录工具
import argparse
import csv
import hashlib
import json
import math
import sys
from datetime import datetime
from dm_env import TimeStep


DEFAULT_CHECKPOINT = PROJECT_ROOT / "runs/act/20261221_000515_924642/best.pt"


def load_policy(
    checkpoint_path: Path, device: torch.device
) -> tuple[ACT, dict[str, torch.Tensor]]:
    # 加载权重
    """
checkpoint
    ↓
实例化 ACT 网络结构
    ↓
加载训练好的模型参数
    ↓
移动到指定设备
    ↓
切换至推理模式
    :param checkpoint_path:权重路径
        指向训练时保存的检查点文件（如 best.pt 或 last.pt），其中包含模型参数、
        动作块长度和训练集统计量。
    :type checkpoint_path: Path
    :param device:指定设备
        模型推理使用的设备，例如 CPU 或 CUDA。统计量保留在 CPU 上。
    :type device: torch.device
    :return:返回实例化的act模型
        和训练集统计量，按 (model, stats) 的顺序组成二元组。
        model 已加载权重、移至指定设备并切换到评估模式。
        stats 包含四个形状为 (14,) 的张量，qpos_mean 和 qpos_std 用于标准化
        关节位置，action_mean 和 action_std 用于将预测动作还原到原始尺度。
    :rtype: tuple[ACT, dict[str, torch.Tensor]]
    """
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=True)
    model = ACT(chunk_size=checkpoint['chunk_size'], pretrained=False)
    # 加载参数
    model.load_state_dict(checkpoint['model'])
    # 移动到指定设备
    model = model.to(device)
    # 推理模式
    model.eval()

    return model, checkpoint['stats']


def preprocess_observation(
    observation: dict,
    stats: dict[str, torch.Tensor],
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """将同一仿真时刻的关节状态和顶部相机图像转换为 ACT 的单样本输入。

    关节状态 (14,) → 按训练集统计量标准化 → 添加批次维 (1, 14)
    RGB 图像 (H, W, 3) → 图像标准化并添加相机维 → 添加批次维 (1, 1, 3, H, W)

    :param observation: 仿真环境返回的观测字典。
        qpos 是左右臂的实测关节状态，images["top"] 是顶部相机的 uint8 RGB 图像。
    :type observation: dict
    :param stats: load_policy 返回的训练集统计量。这里用形状为 (14,) 的
        qpos_mean 和 qpos_std 对每个关节维度分别进行标准化。
    :type stats: dict[str, torch.Tensor]
    :param device: 推理设备，应与 ACT 模型所在的设备一致。
    :type device: torch.device
    :return: 按 (qpos, image) 顺序返回两个位于指定设备上的浮点张量。
        图像的前两个维度分别表示批次大小和相机数量，当前均为 1。
    :rtype: tuple[torch.Tensor, torch.Tensor]
    """
    # 处理关节状态
    qpos = torch.from_numpy(observation['qpos'])
    qpos = (qpos - stats['qpos_mean']) / stats['qpos_std']
    qpos = qpos.unsqueeze(0)
    qpos = qpos.to(device)
    # 处理图像
    image = torch.from_numpy(observation['images']['top'].copy())
    image = normalize_image(image).unsqueeze(0).to(device)

    return qpos, image

@torch.inference_mode()
    # 整个函数执行期间关闭梯度计算及部分自动微分相关的开销，从而减少显存占用、提高推理效率。
def predict_action_chunk(model:ACT,qpos:torch.Tensor,image:torch.Tensor)->torch.Tensor:
    pred_actions,_,_ = model(qpos,image)
    # 这里要去除批次维度
    pred_actions = pred_actions.squeeze(0)

    return pred_actions

def denormalize_action(normalized_action:torch.Tensor,stats:dict[str,torch.Tensor])->np.ndarray:
    """将原来模型输出的标准化动作序列反标准化
    加上原有的均值与标准差
    """
    normalized_action = normalized_action.cpu()
    action = normalized_action*stats['action_std'] + stats['action_mean']
    action = action.numpy()

    return action

def select_action(model:ACT,
                  observation:dict,
                  stats:dict[str,torch.Tensor],
                  device:torch.device,
                  t:int,
                  action_chunk:torch.Tensor|None
)->tuple[np.ndarray,torch.Tensor]:
    chunk_size = model.chunk_size
    action_index = t % chunk_size
    if action_index == 0 or action_chunk is None:
        qpos,image = preprocess_observation(observation,stats,device)
        action_chunk = predict_action_chunk(model,qpos,image)
    action = denormalize_action(action_chunk[action_index,:],stats)

    return action,action_chunk

def temporal_ensemble(all_time_actions:torch.Tensor,
                      action_chunk:torch.Tensor,
                      t:int,
                      decay_rate:float=0.01,
)->torch.Tensor:
    """时间集成函数，对不同时刻相对于同一个时间输出的预测动作做一个加权求和，从而平滑输出的动作
    :param all_time_actions 所有时刻预测动作的缓存函数
    :param action_chunk 当前t时刻返回的预测动作块
    :param t 当前时间帧
    :param decay_rate 权重衰减系数
    """
    all_time_actions[t,t:t+action_chunk.shape[0],:] = action_chunk
    # 提取有效预测时刻
    start_t = max(0,t-action_chunk.shape[0]+1)
    actions_for_current_step = all_time_actions[start_t:t+1,t,:]

    num_predictions = actions_for_current_step.shape[0]
    indices = torch.arange(num_predictions,device=action_chunk.device,dtype=action_chunk.dtype)

    weights = torch.exp(-decay_rate * indices)
    weights = (weights / torch.sum(weights)).unsqueeze(1)
    ensembled_action = (actions_for_current_step * weights).sum(dim=0)

    return ensembled_action



def run_episode(env:control.Environment,
                model:ACT,
                stats:dict[str,torch.Tensor],
                device:torch.device,
                use_temporal:bool=False,
                decay_rate:float=0.01,
                *,
                visualize:bool=True,
                initial_step:TimeStep|None=None,
)->int:
    """运行一轮（回合）"""
    # 初始化参数
    # 批量评估已经记录了初始位置，不能再次 reset 改变方块的位置。
    if initial_step is None:
        time_step = env.reset()
    else:
        time_step = initial_step
    action_chunk = None
    max_reward = 0

    # 创建缓存张量
    if use_temporal:
        all_time_actions = torch.zeros(EPISODE_LEN,EPISODE_LEN+model.chunk_size,14,device=device)

    # 开启仿真交互模式
    if visualize:
        plt.ion()
        fig,ax = plt.subplots()
        image_plot = ax.imshow(time_step.observation['images']['top'])
        ax.axis('off')

    # 仿真循环
    for t in range(EPISODE_LEN):
        # 获取观测
        observation = time_step.observation
        # 模型推理(开启时间集成or关闭)
        if use_temporal:
            qpos,image = preprocess_observation(observation,stats,device)
            action_chunk = predict_action_chunk(model,qpos,image)
            ensembled_action = temporal_ensemble(all_time_actions,action_chunk,t,decay_rate)
            action = denormalize_action(ensembled_action,stats)
        else:
            action,action_chunk = select_action(model,observation,stats,device,t,action_chunk)
        # 仿真执行
        time_step = env.step(action)
        # 仿真可视化
        if visualize and plt.fignum_exists(fig.number):
            image_plot.set_data(time_step.observation['images']['top'])
            plt.pause(0.001)

        max_reward = max(time_step.reward,max_reward)
        if time_step.last():
            if visualize:
                plt.close(fig)
            break

    if t + 1 != EPISODE_LEN or not time_step.last():
        raise RuntimeError(f"仿真回合长度异常，实际执行 {t + 1} 步，预期 {EPISODE_LEN} 步")
    return max_reward



def main()->None:
    """
main()
  ├── 选择推理设备
  ├── 设置模型权重路径
  ├── load_policy()
  ├── make_sim_env()
  ├── run_episode()
  │     ├── preprocess_observation()
  │     ├── predict_action_chunk()
  │     ├── denormalize_action()
  │     └── env.step()
  └── 输出实验结果"""
    if torch.cuda.is_available():
        device = torch.device('cuda:0')
    else:
        device = torch.device('cpu')
    checkpoint_path = PROJECT_ROOT/"runs/act/20261221_000515_924642/best.pt"

    use_temporal = True
    decay_rate = 0.01

    model,stats = load_policy(checkpoint_path,device)
    env = make_sim_env(1)
    max_reward = run_episode(env,model,stats,device,use_temporal,decay_rate)
    print(f"推理设备:{device}\n"
          f"本次最高奖励:{max_reward}\n"
          f"任务是否成功:{max_reward==env.task.max_reward}\n")


def _source_version() -> str:
    """把未提交的本地代码也计入版本，便于追溯影响动作与奖励的修改。"""
    root = Path(__file__).resolve().parent
    files = [root / "evaluate.py", root / "dataset.py"]
    for folder in ("model", "simulation"):
        files.extend(sorted((root / folder).glob("*.py")))
    digest = hashlib.sha256()
    for path in files:
        digest.update(path.relative_to(root).as_posix().encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def evaluate(
    checkpoint_path: Path = DEFAULT_CHECKPOINT,
    num_episodes: int = 50,
    seed: int = 1,
    decay_rate: float = 0.01,
    visualize: bool = False,
) -> Path:
    """只评估启用时间集成的策略。返回本次实验的独立结果目录。"""
    if num_episodes <= 0 or not math.isfinite(decay_rate) or decay_rate < 0:
        raise ValueError("回合数必须为正整数，衰减系数必须是非负有限数")
    checkpoint_path = (PROJECT_ROOT / checkpoint_path).resolve()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(seed)
    model, stats = load_policy(checkpoint_path, device)

    # 训练配置含训练与验证轨迹名单。仿真评估使用新生成的方块位置。
    run_dir = checkpoint_path.parent
    result_dir = run_dir / "evaluations" / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    result_dir.mkdir(parents=True, exist_ok=False)
    train_config = run_dir / "config.json"
    with checkpoint_path.open("rb") as file:
        checkpoint_hash = hashlib.file_digest(file, "sha256").hexdigest()
    config = {
        "task": "sim_transfer_cube_scripted",
        "checkpoint": str(checkpoint_path),
        "checkpoint_sha256": checkpoint_hash,
        "source_sha256": _source_version(),
        "training_config": json.loads(train_config.read_text(encoding="utf-8"))
        if train_config.exists() else None,
        "device": str(device),
        "torch_version": str(torch.__version__),
        "num_episodes": num_episodes,
        "seed": seed,
        "episode_len": EPISODE_LEN,
        "control_timestep": DT,
        "chunk_size": model.chunk_size,
        "use_temporal": True,
        "decay_rate": decay_rate,
        "visualize": visualize,
    }
    (result_dir / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    print(f"时间集成评估，设备 {device}，种子 {seed}，结果目录 {result_dir}", flush=True)

    # 只在创建环境时设种子。每轮 reset 都会从同一随机序列中取下一个方块位置。
    env = make_sim_env(seed)
    successes = 0
    try:
        with (result_dir / "episodes.csv").open("w", newline="", encoding="utf-8") as file:
            writer = csv.writer(file)
            writer.writerow([
                "episode", "cube_x", "cube_y", "cube_z", "steps", "max_reward", "success"
            ])
            for episode in range(1, num_episodes + 1):
                initial_step = env.reset()
                # 在控制前保存世界坐标（米），便于复查失败回合。
                xyz = initial_step.observation["env_state"][:3].copy()
                reward = run_episode(
                    env, model, stats, device, use_temporal=True, decay_rate=decay_rate,
                    visualize=visualize, initial_step=initial_step,
                )
                success = reward == env.task.max_reward
                successes += int(success)
                writer.writerow([episode, *xyz, EPISODE_LEN, reward, int(success)])
                file.flush()  # 每轮落盘，中途停止也能查阅已完成的回合。
                print(
                    f"第 {episode}/{num_episodes} 回合，最高奖励 {reward}，"
                    f"累计成功 {successes}/{episode}（{successes / episode:.1%}）",
                    flush=True,
                )
    finally:
        env.physics.free()

    # 只有全部回合都完成，才写最终汇总。成功取决于回合峰值，末帧允许已放下方块。
    summary = {
        "episodes": num_episodes,
        "successes": successes,
        "failures": num_episodes - successes,
        "success_rate": successes / num_episodes,
        "success_reward": env.task.max_reward,
    }
    (result_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"评估完成，成功 {successes}/{num_episodes}，成功率 {successes / num_episodes:.2%}")
    return result_dir


def _evaluate_from_args() -> None:
    """解析评估参数。单次可视化可使用 --episodes 1 --visualize。"""
    parser = argparse.ArgumentParser(description="ACT 时间集成仿真评估")
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--episodes", type=int, default=50)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--decay-rate", type=float, default=0.01)
    parser.add_argument("--visualize", action="store_true", help="显示顶部相机实时画面")
    args = parser.parse_args()

    evaluate(args.checkpoint, args.episodes, args.seed, args.decay_rate, args.visualize)


if __name__ == "__main__":
    # 直接运行时保留原来的单回合可视化，带参数时使用多回合评估入口。
    if len(sys.argv) == 1:
        main()
    else:
        _evaluate_from_args()

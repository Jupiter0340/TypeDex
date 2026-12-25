"""Transfer Cube 仿真参数，对齐官方 ACT 的 constants.py 和 sim_env.py。"""
# 定义仿真参数、机器人标定参数和公共转换函数
from pathlib import Path


# 从当前文件定位同级目录 assets，启动程序时不依赖工作目录。
ASSETS_DIR = Path(__file__).resolve().parent.parent / "assets"
TRANSFER_CUBE_XML = ASSETS_DIR / "bimanual_viperx_transfer_cube.xml"

# 每 20 ms 下发一次关节绝对位置目标。MuJoCo 的内部积分步长由模型决定。
DT = 0.02
# 每次实验执行步数
EPISODE_LEN = 400
CAMERA_NAME = "top"
IMAGE_HEIGHT = 480
IMAGE_WIDTH = 640

# 每臂前 6 项是关节角（弧度），再接左右指沿各自局部滑动轴的位置（米）。
JOINT_NAMES = ("waist", "shoulder", "elbow", "forearm_roll", "wrist_angle", "wrist_rotate")
# 官方 reset 使用 ±0.02239 m，与 XML 关键帧的 ±0.024 m 有区别。
# 前六个旋转关节，后两个是滑动关节
_SINGLE_ARM_POSE = (0.0, -0.96, 1.16, 0.0, -0.3, 0.0, 0.02239, -0.02239)
START_ARM_POSE = _SINGLE_ARM_POSE + _SINGLE_ARM_POSE  # 左臂在前，右臂在后，共 16 项

# 示教中的夹爪开合量 0 和 1 对应的单指位置（米）。保留官方标定值，
# 避免用 XML 执行器限位 0.021～0.057 m 重新缩放训练数据。
PUPPET_GRIPPER_POSITION_CLOSE = 0.01844
PUPPET_GRIPPER_POSITION_OPEN = 0.05800


def normalize_gripper_position(position: float) -> float:
    """将实测左指位置（米）转换为 ACT 状态中的夹爪开合量。
    将实际的position转为相对开合量"""
    span = PUPPET_GRIPPER_POSITION_OPEN - PUPPET_GRIPPER_POSITION_CLOSE
    return (position - PUPPET_GRIPPER_POSITION_CLOSE) / span


def denormalize_gripper_position(opening: float) -> float:
    """将 ACT 开合指令还原为左指绝对目标（米），右指使用其相反数。
    返回得到的position（即当前手指的位置）
    """
    span = PUPPET_GRIPPER_POSITION_OPEN - PUPPET_GRIPPER_POSITION_CLOSE
    return PUPPET_GRIPPER_POSITION_CLOSE + opening * span

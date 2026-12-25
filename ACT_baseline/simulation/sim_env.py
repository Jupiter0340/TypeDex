"""双臂方块交接环境。reset 和 step 返回 dm_env.TimeStep，图像只取训练使用的 top。"""
# 使用constants中的参数和函数，实现具体的机器人仿真任务。
import numpy as np
# 加载机器人模型
from dm_control import mujoco
# 创建仿真环境，管理流程
from dm_control.rl import control
# 提供机器人任务的基类
from dm_control.suite import base
# 定义动作和观测的数据规格
from dm_env import specs

from .constants import (
    CAMERA_NAME,
    DT,# 控制下发周期
    EPISODE_LEN,# 每次仿真实验的控制步数400
    IMAGE_HEIGHT,
    IMAGE_WIDTH,
    PUPPET_GRIPPER_POSITION_CLOSE,
    PUPPET_GRIPPER_POSITION_OPEN,
    START_ARM_POSE,
    TRANSFER_CUBE_XML,# XML 文件路径
    denormalize_gripper_position,
    normalize_gripper_position,
)


def action_to_control(action: np.ndarray) -> np.ndarray:
    """
    ACT算法与mojoco仿真环境之间的动作接口转换函数
    （14，）->（16，）
    ACT 预测的动作 ->	MuJoCo 执行器控制指令
    """
    # 将变量action转为numpy数组，强制其数据类型为64位浮点数
    action = np.asarray(action, dtype=np.float64)
    # 检查是否存在非法数值
    if action.shape != (14,) or not np.isfinite(action).all():
        raise ValueError("动作必须是形状 (14,) 的有限数值，单次只执行一个时间步")

    # 左臂在前，右臂在后。每臂前六项为关节角（弧度），最后一项为夹爪开合量。
    commands = np.empty((2, 8), dtype=np.float64)
    for side, arm in enumerate(action.reshape(2, 7)):
        # side	 int	    机械臂编号，0为左臂，1为右臂
        # arm  np.ndarray	当前机械臂的7维动作数据
        commands[side, :6] = arm[:6]
        # 两根手指沿局部滑动轴对称移动（米），执行器物理限位由 XML 指定。
        finger = denormalize_gripper_position(arm[6])
        # 夹爪有两侧，另外一侧直接取反即可
        commands[side, 6:] = (finger, -finger)
    return commands.reshape(16)


class TransferCubeTask(base.Task):
    """定义起始状态、观测和奖励，控制周期及回合计数交给 dm_control。
        仿真环境核心任务类
    """

    max_reward = 4

    def action_spec(self, physics: mujoco.Physics) -> specs.Array:
        # 对外使用 ACT 的 14 维接口，不能沿用底层 16 个执行器的规格。
        """负责声明数据规格，实际的动作转换和有效性检查由其他函数完成"""
        return specs.Array((14,), np.float32, name="action")

    def initialize_episode(self, physics: mujoco.Physics) -> None:
        """初始化仿真环境"""
        # 同步实测初值和伺服目标，防止第一步向零位跳动。
        physics.data.qpos[:16] = START_ARM_POSE
        physics.data.ctrl[:] = START_ARM_POSE

        # 随机初始化方块位置 此处在均匀分布中随机采样，高度固定
        position = self.random.uniform((0.0, 0.4, 0.05), (0.2, 0.6, 0.05))
        # 调用.named访问xml文件中对应名字[red_box_joint]的物理数据，后四项为单位四元数，顺序 w、x、y、z。
        physics.named.data.qpos["red_box_joint"] = (*position, 1.0, 0.0, 0.0, 0.0)
        super().initialize_episode(physics)

    def before_step(self, action: np.ndarray, physics: mujoco.Physics) -> None:
        """
        执行控制指令
        :param action: 待执行的动作
        :param physics: 仿真环境
        :return: 无返回值
        """
        physics.set_control(action_to_control(action))

    def observation_spec(self, physics: mujoco.Physics) -> dict:
        """定义观测空间
        :returns: qpos: 双臂实际关节状态
                  qvel: 双臂关节速度及夹爪开合速度
                  env_state: 方块的位置和姿态
                  images[top]:顶部摄像机图像
                """
        return {
            "qpos": specs.Array((14,), np.float32),
            "qvel": specs.Array((14,), np.float32),
            "env_state": specs.Array((7,), np.float64),
            "images": {CAMERA_NAME: specs.Array((IMAGE_HEIGHT, IMAGE_WIDTH, 3), np.uint8)},
        }

    def get_observation(self, physics: mujoco.Physics) -> dict:
        """读取同一时刻的双臂状态和 RGB 图像。ACT 只使用 qpos 和 images[top]。"""
        # 每臂保留六个旋转关节和左指。复制数据，避免后续仿真改写历史观测。
        qpos = physics.data.qpos[:16].reshape(2, 8)[:, :7].astype(np.float32)
        qvel = physics.data.qvel[:16].reshape(2, 8)[:, :7].astype(np.float32)
        for side in range(2):
            # 计算夹爪的相对位置
            qpos[side, 6] = normalize_gripper_position(qpos[side, 6])
        # 开合速度是开合量对时间的导数，只需除以行程，无需减去闭合位置。
        qvel[:, 6] /= PUPPET_GRIPPER_POSITION_OPEN - PUPPET_GRIPPER_POSITION_CLOSE
        image = physics.render(height=IMAGE_HEIGHT, width=IMAGE_WIDTH, camera_id=CAMERA_NAME)
        return {
            "qpos": qpos.reshape(14),
            "qvel": qvel.reshape(14),
            "env_state": physics.named.data.qpos["red_box_joint"].copy(),
            "images": {CAMERA_NAME: image},
        }

    def get_reward(self, physics: mujoco.Physics) -> int:
        """按当前接触判分。评估时取整回合最高分，达到 4 分即成功。"""
        # geom 几何体
        # name2id 根据geom的名称查询对应的整数id
        box_id = physics.model.name2id("red_box", "geom")
        # 创建空字典
        touching = set()
        # 获取所有和方块接触的物体id
        for contact in physics.data.contact[:physics.data.ncon]:
            # 接触对的记录顺序不影响判断，只收集与方块接触的几何体。
            if contact.geom1 == box_id:
                touching.add(contact.geom2)
            elif contact.geom2 == box_id:
                touching.add(contact.geom1)
        # torching最后只保留接触方块的id

        # 按官方任务检查左臂左指和右臂右指。双臂同时接触时优先计算左臂得分。
        """
| 奖励 | 判断条件 | 对应任务阶段 |
| 0 | 指定夹指均未接触方块 | 尚未抓取 |
| 1 | 右臂指定夹指接触方块，方块接触桌面 | 右臂尝试抓取 |
| 2 | 右臂指定夹指接触方块，方块离开桌面 | 右臂抬起方块 |
| 3 | 左臂指定夹指接触方块，方块接触桌面 | 左臂尝试接管 |
| 4 | 左臂指定夹指接触方块，方块离开桌面 | 满足交接成功判据 |
        """
        on_table = physics.model.name2id("table", "geom") in touching
        if physics.model.name2id("vx300s_left/10_left_gripper_finger", "geom") in touching:
            return 3 if on_table else 4
        if physics.model.name2id("vx300s_right/10_right_gripper_finger", "geom") in touching:
            return 1 if on_table else 2
        return 0


def make_sim_env(seed: int = 1000) -> control.Environment:
    """创建环境。先 reset 获取首帧，再逐步传入动作，第 400 步返回 LAST。"""
    physics = mujoco.Physics.from_xml_path(str(TRANSFER_CUBE_XML))
    return control.Environment(
        physics=physics,
        task=TransferCubeTask(random=seed),
        control_timestep=DT,
        time_limit=EPISODE_LEN * DT,
    )

import copy
import os

from isaaclab.envs import ViewerCfg
from isaaclab.utils import configclass

import instinctlab.tasks.parkour.mdp as mdp
from instinctlab.assets.unitree_g1 import (
    G1_29DOF_LINKS,
    G1_29DOF_TORSOBASE_POPSICLE_CFG,
    G1_29Dof_TorsoBase_symmetric_augmentation_joint_mapping,
    G1_29Dof_TorsoBase_symmetric_augmentation_joint_reverse_buf,
    beyondmimic_g1_29dof_actuators,
    beyondmimic_g1_29dof_delayed_actuators,
)
from instinctlab.motion_reference import MotionReferenceManagerCfg
from instinctlab.motion_reference.motion_files.amass_motion_cfg import AmassMotionCfg as AmassMotionCfgBase
from instinctlab.motion_reference.utils import motion_interpolate_bilinear
from instinctlab.sensors import get_link_prim_targets
from instinctlab.tasks.parkour.config.parkour_env_cfg import ROUGH_TERRAINS_CFG, ParkourEnvCfg

__file_dir__ = os.path.dirname(os.path.realpath(__file__))
G1_CFG = copy.deepcopy(G1_29DOF_TORSOBASE_POPSICLE_CFG)
G1_CFG.spawn.merge_fixed_joints = True
G1_CFG.init_state.pos = (0.0, 0.0, 0.9)
G1_with_shoe_CFG = copy.deepcopy(G1_CFG)
G1_with_shoe_CFG.spawn.asset_path = os.path.abspath(
    f"{__file_dir__}/../../urdf/g1_29dof_torsoBase_popsicle_with_shoe.urdf"
)


# ── 运动参考数据源配置 ──────────────────────────────────────────────────────
# 指定从哪里加载 AMASS 运动数据，用于 AMP 判别器的参考运动
@configclass
class AmassMotionCfg(AmassMotionCfgBase):
    # 运动数据根目录，YAML 里的相对路径会拼到这个目录下
    path = os.path.expanduser("~/Datasets/unitree_g1")
    # 设为 None 表示数据已经是预重定向格式（*_retargeted.npz），加载时不再调 SMPL→G1 重定向函数
    retargetting_func = None
    # YAML 筛选文件：列出哪些 .npz 加入训练池。文件名含义：parkour 动作但不包含跑步（run）
    filtered_motion_selection_filepath = os.path.expanduser("~/Datasets/unitree_g1/parkour_motion_without_run.yaml")
    # 每个环境 reset 时从运动序列 [0%, 90%] 范围内随机选一个起始帧，避免总是从头开始
    motion_start_from_middle_range = [0.0, 0.9]
    # reset 时 base 高度偏移（m），0 表示不做偏移
    motion_start_height_offset = 0.0
    # 不强制将 link 抬到地面以上（AMASS 数据已做地面处理）
    ensure_link_below_zero_ground = False
    # 运动数据缓存设备：output_device = 跟训练设备一致（GPU）
    buffer_device = "output_device"
    # 帧间插值函数：双线性插值，让运动数据的帧率匹配 RL 环境步长
    motion_interpolate_func = motion_interpolate_bilinear
    # 速度估计方法：前向差分，用于从关节位置计算关节速度
    velocity_estimation_method = "frontward"


# ── 运动参考管理器 ──────────────────────────────────────────────────────────
# MotionReferenceManager 是继承自 IsaacLab Sensor 的自定义传感器实体
# 它负责：①加载运动文件 ②将运动轨迹分配到每个并行环境 ③每步输出当前帧的参考姿态
motion_reference_cfg = MotionReferenceManagerCfg(
    # 挂载点：每个环境中 Robot 的 torso_link 上
    prim_path="{ENV_REGEX_NS}/Robot/torso_link",
    # 机器人 URDF 路径，用于构建运动学链（FK 计算 link 位置/姿态/速度）
    robot_model_path=G1_CFG.spawn.asset_path,
    # 参考骨架在 USD Stage 中的 prim 路径（可视化用，每个 env 一个 RobotReference）
    reference_prim_path="/World/envs/env_.*/RobotReference/torso_link",
    # ── 对称增强 ───────────────────────────────────────────────────────────────
    # 将一条运动轨迹镜像为左右两条，数据量翻倍。原理：
    #   1. 把 left 关节的值赋给 right（按 joint_mapping 查找对应关节）
    #   2. 对特定轴（roll/yaw）翻转符号（reverse_buf=-1），因为镜像时旋转方向相反
    #   3. pitch 轴不变号（reverse_buf=+1），因为屈伸方向左右一致
    #   4. 中间轴（waist_pitch/waist_roll/waist_yaw）映射到自身，roll/yaw 翻转 pitch 不变

    # link 级别：14 个关注 link 的左右镜像映射
    # [0,1,   3,2,   5,4,   7,6,   9,8,   11,10,  13,12]
    #  pelvis→pelvis, torso→torso, left_shoulder↔right_shoulder, ...
    symmetric_augmentation_link_mapping=[0, 1, 3, 2, 5, 4, 7, 6, 9, 8, 11, 10, 13, 12],

    # 关节级别：29 个关节的左右镜像映射
    # 例: left_shoulder_pitch(0)→right_shoulder_pitch(1), left_hip_roll(15)→right_hip_roll(16)
    symmetric_augmentation_joint_mapping=G1_29Dof_TorsoBase_symmetric_augmentation_joint_mapping,

    # 翻转标志：+1=不需要翻转符号, -1=镜像后需要取反
    # pitch 类(pitch/knee/ankle_pitch/elbow) → +1（左右屈伸同向）
    # roll/yaw 类(shoulder_roll/hip_roll/waist_yaw/ankle_roll) → -1（镜像后旋转方向相反）
    symmetric_augmentation_joint_reverse_buf=G1_29Dof_TorsoBase_symmetric_augmentation_joint_reverse_buf,
    # 运动数据帧间隔 = 0.02s（50Hz），与 RL 控制频率一致
    frame_interval_s=0.02,
    # 传感器更新周期 = 0.02s（每个 sim step 都更新运动参考帧）
    update_period=0.02,
    # 每次查询返回未来 10 帧的参考数据（前瞻窗口，用于 tracking/imitation 奖励）
    num_frames=10,
    # 运动缓冲区：这里只有一个名为 "run_walk" 的池，所有环境共享
    motion_buffers={
        "run_walk": AmassMotionCfg(),
    },
    # 需要计算世界位姿/线速度/角速度的机器人 link 列表（用于 link 级模仿奖励）
    link_of_interests=[
        "pelvis",
        "torso_link",
        "left_shoulder_roll_link",
        "right_shoulder_roll_link",
        "left_elbow_link",
        "right_elbow_link",
        "left_wrist_yaw_link",
        "right_wrist_yaw_link",
        "left_hip_roll_link",
        "right_hip_roll_link",
        "left_knee_link",
        "right_knee_link",
        "left_ankle_roll_link",
        "right_ankle_roll_link",
    ],
    # 多进程分配策略："Even" = 每个进程均分运动文件
    mp_split_method="Even",
)


# ── Play 模式地形：去掉围墙 ─────────────────────────────────────────────────
# 深拷贝训练地形配置，把所有子地形的围墙概率改为 0
# Play 模式下不需要围墙围栏，方便观察机器人运动
ROUGH_TERRAINS_CFG_PLAY = copy.deepcopy(ROUGH_TERRAINS_CFG)
for sub_terrain_name, sub_terrain_cfg in ROUGH_TERRAINS_CFG_PLAY.sub_terrains.items():
    sub_terrain_cfg.wall_prob = [0.0, 0.0, 0.0, 0.0]


# ── G1 Parkour 训练环境配置（粗糙地形版） ────────────────────────────────────
# 继承 ParkourEnvCfg 的通用逻辑（传感器、奖励、命令等），覆写 G1 专属部分
@configclass
class G1ParkourRoughEnvCfg(ParkourEnvCfg):
    def __post_init__(self):
        # 先跑父类 ParkourEnvCfg 的初始化（地形、相机、奖励、终止条件等）
        super().__post_init__()

        # ── 地形 ──
        # 使用 10 种复杂程序化地形（粗糙地、间隙、台阶、斜坡、障碍物等）
        self.scene.terrain.terrain_generator = ROUGH_TERRAINS_CFG

        # ── 机器人 ──
        # G1 29dof，torso_base 为基座（不是 pelvis），融合固定关节
        self.scene.robot = G1_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
        # 使用 BeyondMimic 风格的关节致动器（带延迟观测，用于 sim-to-real）
        self.scene.robot.actuators = beyondmimic_g1_29dof_delayed_actuators

        # ── 深度相机 ──
        # 把 G1 的 link 视觉体加入相机射线目标（否则射线会穿透自己）
        self.scene.camera.mesh_prim_paths.extend(get_link_prim_targets(G1_29DOF_LINKS))

        # ── 运动参考 ──
        # 挂载 MotionReferenceManager 传感器，提供 AMP 判别器的参考运动
        self.scene.motion_reference = motion_reference_cfg


# ── 鞋子配置 Mixin ──────────────────────────────────────────────────────────
# G1 有 "barefoot" 和 "with_shoe" 两种 URDF。穿鞋版脚底更厚，VolumePoints 和
# feet_at_plane 奖励的碰撞检测参数需要微调
class ShoeConfigMixin:
    def apply_shoe_config(self):
        # 替换为穿鞋版 URDF
        self.scene.robot = G1_with_shoe_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
        # VolumePoints 采样范围下移（鞋底更厚）
        self.scene.leg_volume_points.points_generator.z_min = -0.063
        self.scene.leg_volume_points.points_generator.z_max = -0.023
        # 脚掌高度偏移增大（鞋底厚度补偿）
        self.rewards.rewards.feet_at_plane.params["height_offset"] = 0.058


# ── G1 Parkour Play 环境配置 ─────────────────────────────────────────────────
# 训练用 4096 envs，Play 只需要 10 个环境用于回放/导出
@configclass
class G1ParkourRoughEnvCfg_PLAY(G1ParkourRoughEnvCfg):
    def __post_init__(self):
        super().__post_init__()

        # Play 版地形：去掉围墙，减少地形行列数以节省显存
        self.scene.terrain.terrain_generator = ROUGH_TERRAINS_CFG_PLAY

        # 只开 10 个并行环境（训练是 4096）
        self.scene.num_envs = 10
        # 相机初始视角
        self.viewer = ViewerCfg(
            eye=[4.0, 0.75, 1.0],
            lookat=[0.0, 0.75, 0.0],
            origin_type="asset_root",
            asset_name="robot",
        )

        self.scene.env_spacing = 2.5
        self.episode_length_s = 10

        # Play 模式下不因基座高度过低而终止（方便观察倒地过程）
        self.terminations.root_height = None

        # 缩减地形网格规模，降低显存
        if self.scene.terrain.terrain_generator is not None:
            self.scene.terrain.terrain_generator.num_rows = 4
            self.scene.terrain.terrain_generator.num_cols = 10

        # 开启调试可视化：腿部 VolumePoints 和速度指令
        self.scene.leg_volume_points.debug_vis = True
        self.commands.base_velocity.debug_vis = True

        # 关闭物理材质随机化（Play 不需要 domain randomization）
        self.events.physics_material = None
        # Reset 时不加关节噪声（回放需要精确复现）
        self.events.reset_robot_joints.params = {
            "position_range": (0.0, 0.0),
            "velocity_range": (0.0, 0.0),
        }


# ── 最终训练配置：粗糙地形 + 穿鞋版 G1 ─────────────────────────────────────
@configclass
class G1ParkourEnvCfg(G1ParkourRoughEnvCfg, ShoeConfigMixin):
    """Parkour 训练任务入口，注册为 Instinct-Parkour-Target-Amp-G1-v0"""
    def __post_init__(self):
        super().__post_init__()
        self.apply_shoe_config()


# ── 最终 Play 配置：Play 版地形 + 穿鞋版 G1 ─────────────────────────────────
@configclass
class G1ParkourEnvCfg_PLAY(G1ParkourRoughEnvCfg_PLAY, ShoeConfigMixin):
    """Parkour Play 任务入口，注册为 Instinct-Parkour-Target-Amp-G1-Play-v0"""
    def __post_init__(self):
        super().__post_init__()
        self.apply_shoe_config()

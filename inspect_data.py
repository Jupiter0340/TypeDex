import h5py
import numpy as np
import torch

file_path = "data/sim_transfer_cube_scripted/episode_44.hdf5"

"""
    action: 专家控制指令 (400,14), float32
    observation:
        images/top: 顶部摄像头图像(400,480,640,3)
        qpos: 实际关节位置(400,14)
        qvel: 实际关节速度(400,14)
"""

def extract_action_chunk(actions:h5py.Dataset,start_ts:int,chunk_size:int)->tuple[np.ndarray,np.ndarray]:
    # 提取有效动作
    action_chunk = actions[start_ts:start_ts + chunk_size]
    action_len = action_chunk.shape[0]
    action_dim = actions.shape[1]

    # 对动作序列进行零填充
    padded_action = np.zeros((chunk_size, action_dim), dtype=actions.dtype)
    padded_action[:action_len] = action_chunk

    # 构建填充掩码
    is_pad = np.zeros(chunk_size, dtype=bool)
    is_pad[action_len:] = True

    return padded_action, is_pad


with h5py.File(file_path,"r") as f:
    root_keys = list(f.keys())
    print(root_keys)
    print(f"{f['action'].shape} and {f['action'].dtype}")
    observations_keys = list(f['observations'].keys())
    print(f"{observations_keys}")
    #打印observations中的数据的形状和类型
    camera_names = list(f['observations/images'].keys())
    print(f"images:{camera_names}")
    top_images = f['observations/images/top']
    print(f"top_images.shape:{top_images.shape} | top.dtype:{top_images.dtype}")
    qpos = f['observations/qpos']
    print(f"{qpos.dtype},{qpos.shape}")
    qvel = f['observations/qvel']
    print(f"{qvel.dtype},{qvel.shape}")

    #提取训练样本
    start_ts = 350
    chunk_size = 100
    image = f['observations/images/top'][start_ts]
    current_qpos = f['observations/qpos'][start_ts]

    padded_action, is_pad = extract_action_chunk(f['action'], start_ts, chunk_size)
    print(padded_action.shape)
    print(is_pad.shape)
    print(is_pad.sum())

    #转换为张量(3,480,640)
    image_tensor = torch.from_numpy(image).permute(2,0,1).float()/255
    print(image_tensor.min(),image_tensor.max(),image_tensor.dtype,image_tensor.shape)

    qpos_tensor = torch.from_numpy(current_qpos).float()
    action_tensor = torch.from_numpy(padded_action).float()
    is_pad_tensor = torch.from_numpy(is_pad)






import torch
# model_path = "/home/user/robotera/H2O_Sim_Real_reshuffle/H2O_real/mujoco_sim2sim/models/STUDENT/25_05_07_00-07-38_g1_rot_local_testmodel_19000.pt"  # 替换为你的 policy.pt 路径
model_path = "/home/user/robotera/H2O_Sim_Real_reshuffle/H2O_real/mujoco_sim2sim/models/STUDENT/model_30000.pt"  # 替换为你的 policy.pt 路径

try:
    model = torch.jit.load(model_path)
    print("模型加载成功！")
except Exception as e:
    print(f"加载模型错误: {e}")
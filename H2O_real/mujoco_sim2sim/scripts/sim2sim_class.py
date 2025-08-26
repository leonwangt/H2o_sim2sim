# logs 原作者没提供sim2sim，这里需要自己写一下

### motions
from phc.utils.motion_lib_g1 import MotionLibG1 
from phc.utils.motion_lib_h1 import MotionLibH1 
from smpl_sim.poselib.skeleton.skeleton3d import SkeletonTree
from phc.utils import torch_utils
### base
import math
import numpy as np
import mujoco
import mujoco.viewer
import time
from collections import deque
from scipy.spatial.transform import Rotation as R
import os
import torch
# LEGGED_GYM_ROOT_DIR = "/home/zhushiyu/文档/H2O/human2humanoid-main/legged_gym/"
MUJOCO_TREE_ROOT_DIR = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))
print(f"<<<<<<<<<<{MUJOCO_TREE_ROOT_DIR}>>>>>>>>>>>")
from logger import Logger



class Sim2simCfg():
    class sim_config:
        # mujoco_model_path = f'{MUJOCO_TREE_ROOT_DIR}/unitree_robots/g1_19dof/xml/g1_scene.xml' # TODO 换成自己的xml
        mujoco_model_path = f'{MUJOCO_TREE_ROOT_DIR}/unitree_robots/h1/h1_scene.xml' # TODO 换成自己的xml
        sim_duration = 60.0
        dt = 0.005                #200HZ 这个原来是0.02，改为0.005后脚不抖了？？？？
        decimation = 4     #10:20HZ      #4:50HZ 
        sim_dt = dt * decimation
    class robot_config:
        ## NOTE：realG1 params
        # kps = np.array([200, 150, 150, 200, 20,        200, 150, 150, 200, 20,      200,      20,20,20,20,      20,20,20,20], dtype=np.double)
        # kds = np.array([5, 5, 5 , 5, 2,        5, 5, 5, 5, 2,       5,        0.5, 0.5, 0.5, 0.5,     0.5, 0.5, 0.5, 0.5], dtype=np.double)
        ## NOTE: isaac params
        kps = np.array([100, 100, 100, 200, 20,     100, 100, 100, 200, 20,       400,      90,60,20,60,      90,60,20,60], dtype=np.double)
        kds = np.array([2.5, 2.5, 2.5, 5.0, 0.2,      2.5, 2.5, 2.5, 5.0, 0.2,        5.0,        2.0, 1.0, 0.4, 1.0,     2.0, 1.0, 0.4, 1.0], dtype=np.double)
        tau_limit = 100. # * np.ones(19, dtype=np.double)    
        # default_angles = np.array([-0.1,  0.0,  0.0,  0.3, -0.2,  
        #                             -0.1,  0.0,  0.0,  0.3, -0.2, 
        #                             0.0,
        #                             0.0, 0.0, 0.0, 0.0,
        #                             0.0, 0.0, 0.0, 0.0,]) 
        default_angles = np.array([-0.0,  0.0,  -0.4,  0.8, -0.4,  
                            0.0,  -0.0,  -0.4, 0.8 ,-0.4, 
                            0.0,
                            0.0, 0.0, 0.0, 0.0,
                            0.0, 0.0, 0.0, 0.0,]) 
        
        # default_angles = np.array([-0.,  0.0,  0.0,  0., -0.,  
        #                     -0.,  0.0,  0.0,  0., -0., 
        #                     0.0,
        #                     0.0, 0.0, 0.0, 0.0,
        #                     0.0, 0.0, 0.0, 0.0,]) 
    class env:
        num_actions = 19
        num_single_obs = 63 # proprioeception
        frame_stack = 25
        ##这里的18是因为只用了ref_pod_pos vel没有用diff_local_body_pos （因为这个量有可能会涉及到全局坐标）
        num_observations = 90 + num_single_obs * frame_stack # 81-63=18   只少了9 这里改过 # TODO 这里改过 81---90
    class normalization:
        clip_actions = 100
        clip_observations = 100.
        action_scale = 0.25



class ElasticBand: 
    def __init__(self):
        self.stiffness = 200
        self.damping = 100
        self.point = np.array([0, 0, 3])
        self.length = 0
        self.enable = True

    def Advance(self, x, dx):
        """
        Args:
          δx: desired position - current position
          dx: current velocity
        """
        δx = self.point - x
        distance = np.linalg.norm(δx)
        direction = δx / distance
        v = np.dot(dx, direction)
        f = (self.stiffness * (distance - self.length) - self.damping * v) * direction
        return f

    def MujuocoKeyCallback(self, key):
        glfw = mujoco.glfw.glfw
        if key == glfw.KEY_7:
            self.length -= 0.1
        if key == glfw.KEY_8:
            self.length += 0.1
        if key == glfw.KEY_9:
            self.enable = not self.enable





class LoadMotions:
    def __init__(self, motion_path):
        #### task
        self.ref_motion_cache = {}
        self.motion_ids = torch.arange(1)
        self.motion_path = motion_path
        # self.episode_length_buf = 0
        self._load_motion()
        #### track_ids
        self.teleop_selected_keypoints_names = []
        self._body_list = []
        self._track_bodies_id = [self._body_list.index(body_name) for body_name in self.teleop_selected_keypoints_names] # 读取特征点关节点的id  e.g.[0,4,5, 6,7,8]
        self._track_bodies_extend_id = self._track_bodies_id + [20,21,22] # 头和手 就是那三个 但是这样成世界坐标系下的里面了
        self.motion_start_times = torch.zeros(1, dtype=torch.float32)
        self.motion_len         = torch.zeros(1, dtype=torch.float32)
        self.offset = None ###torch.zeros(1, 3, dtype=torch.float32)
        self.motion_push_dt = 0.005 * 4
        
        #ref_pos init

    # ----------- load motions from AMASS ------------------------
    def _load_motion(self):
        # urdf文件安   
        # skeleton_path = f'{MUJOCO_TREE_ROOT_DIR}/unitree_robots/g1_19dof/xml/g1_phc.xml'
        skeleton_path = f'{MUJOCO_TREE_ROOT_DIR}/unitree_robots/h1/h1.xml'
        # motion解析 注意这个要换成自己的motion文件
        # self._motion_lib = MotionLibG1(motion_file=self.motion_path, device="cpu", masterfoot_conifg=None, fix_height=False,  multi_thread=False,  mjcf_file=skeleton_path, extend_head=True) #multi_thread=True doesn't work
        self._motion_lib = MotionLibH1(motion_file=self.motion_path, device="cpu", masterfoot_conifg=None, fix_height=False,  multi_thread=False,  mjcf_file=skeleton_path, extend_head=True) #multi_thread=True doesn't work

        # skeleton解析
        sk_tree = SkeletonTree.from_mjcf(skeleton_path)
        num_envs = 1
        skeleton_trees = [sk_tree] * num_envs
        self._motion_lib.load_motions(skeleton_trees=skeleton_trees, gender_betas=[torch.zeros(17)] * num_envs, limb_weights=[np.zeros(10)] * num_envs, random_sample=False)
        # self.motion_dt = self._motion_lib._motion_dt

    ## NOTE：
    # def _get_state_from_motionlib_cache(self, motion_ids, motion_times, offset=None):
    #     motion_res = self._motion_lib.get_motion_state(motion_ids, motion_times, offset=self.offset)
    #     return motion_res


    ## 
    def _get_state_from_motionlib_cache(self, motion_ids, motion_times, offset=None):
        ## Cache the motion + offset
        # import ipdb; ipdb.set_trace()
        if offset is None  or not "motion_ids" in self.ref_motion_cache or self.ref_motion_cache['offset'] is None or len(self.ref_motion_cache['motion_ids']) != len(motion_ids) or len(self.ref_motion_cache['offset']) != len(offset) \
            or  (self.ref_motion_cache['motion_ids'] - motion_ids).abs().sum() + (self.ref_motion_cache['motion_times'] - motion_times).abs().sum() + (self.ref_motion_cache['offset'] - offset).abs().sum() > 0 :
            # import ipdb; ipdb.set_trace()
            self.ref_motion_cache['motion_ids'] = motion_ids.clone()  # need to clone; otherwise will be overriden
            self.ref_motion_cache['motion_times'] = motion_times.clone()  # need to clone; otherwise will be overriden
            self.ref_motion_cache['offset'] = offset.clone() if not offset is None else None
        else:
            return self.ref_motion_cache
        motion_res = self._motion_lib.get_motion_state(motion_ids, motion_times, offset=offset)
        # import ipdb; ipdb.set_trace()
        self.ref_motion_cache.update(motion_res)

        return self.ref_motion_cache

    ## NOTE: not used
    # def compute_imitation_observations_teleop_max_local(self, ref_root_pos, ref_body_pos, ref_body_vel, root_rot, time_steps):
    #     obs = []
    #     B = 1
    #     J = len(self._track_bodies_extend_id)

    #     local_ref_body_pos = ref_body_pos.view(B, time_steps, J, 3) - ref_root_pos.view(B, 1, 1, 3)  # preserves the body position
    #     # ================
    #     obs.append(local_ref_body_pos.view(B, time_steps, -1))  # 1 * timestep * J * 3
    #     obs.append(ref_body_vel.view(B, time_steps, -1))  # timestep  * J * 3
    #     obs = torch.cat(obs, dim=-1).view(B, -1)
    #     return obs 


    def compute_imitation_observations_teleop_max_local(self, root_pos,root_rot,body_pos_subset, ref_body_pos, ref_body_vel,  time_steps ):
        obs = []
        B = 1
        J = len(self._track_bodies_extend_id)
        # B, J, _ = body_pos.shape  #B为环境数 ，J为track_link_ids的数目 + head  or hands   
        # ================
        heading_inv_rot = torch_utils.calc_heading_quat_inv(root_rot)   #0
        # heading_inv_ref_rot = torch_utils.calc_heading_quat_inv(ref_root_rot)
        heading_inv_rot_expand = heading_inv_rot.unsqueeze(-2).repeat((1, J, 1)).repeat_interleave(time_steps, 0) # 1 3 4 
        # heading_inv_ref_rot_expand = heading_inv_ref_rot.unsqueeze(-2).repeat((1, J, 1)).repeat_interleave(time_steps, 0) # 1 3 4 
        # ================ 
        local_ref_body_pos = ref_body_pos.view(B, time_steps, J, 3) - root_pos.view(B, 1, 1, 3)  # preserves the body position
        local_ref_body_pos_obs = torch_utils.my_quat_rotate(heading_inv_rot_expand.view(-1, 4), local_ref_body_pos.view(-1, 3))
        local_ref_body_vel_obs = torch_utils.my_quat_rotate(heading_inv_rot_expand.view(-1, 4), ref_body_vel.view(-1, 3))
        diff_global_body_pos =ref_body_pos.view(B, time_steps, J, 3) - body_pos_subset.view(B, time_steps, J, 3)
        # diff_local_body_pos_flat =ref_body_pos.view(B, time_steps, J, 3) - body_pos_subset.view(B, time_steps, J, 3)
        diff_local_body_pos_flat = torch_utils.my_quat_rotate(heading_inv_rot_expand.view(-1, 4), diff_global_body_pos.view(-1, 3)) # 对diff_global_body_pos进行相对heading_inv_rot_expand的旋转

        # ================
        obs.append(diff_local_body_pos_flat.view(B, time_steps, -1))  # timestep  * J * 3
        obs.append(local_ref_body_pos_obs.view(B, time_steps, -1))  # 1 * timestep * J * 3
        obs.append(local_ref_body_vel_obs.view(B, time_steps, -1))  # timestep  * J * 3
        obs = torch.cat(obs, dim=-1).view(B, -1)
        # print('ref_root_pos', ref_root_pos.shape)
        # print('ref_body_pos', ref_body_pos.shape)
        # print('ref_body_vel', ref_body_vel.shape)
        # print('local_ref_body_pos_obs', local_ref_body_pos_obs.shape)
        # print('local_ref_body_vel_obs', local_ref_body_vel_obs.shape)
        # print('obs', obs.shape)
        return obs 
    # def compute_imitation_observations_teleop_max_local_match_h2o(self, root_pos, root_rot, body_pos,  ref_body_pos, ref_body_vel, time_steps,  ref_episodic_offset = None, ref_vel_in_task_obs = True):
    #     obs = []
    #     B = 1
    #     J = len(self._track_bodies_extend_id)
    #     # B, J, _ = body_pos.shape  #B为环境数 ，J为track_link_ids的数目 + head  or hands   
    #     # ================
    #     heading_inv_rot = torch_utils.calc_heading_quat_inv(root_rot)   #0
    #     # heading_inv_ref_rot = torch_utils.calc_heading_quat_inv(ref_root_rot)
    #     heading_inv_rot_expand = heading_inv_rot.unsqueeze(-2).repeat((1, J, 1)).repeat_interleave(time_steps, 0) # 1 3 4 
    #     # heading_inv_ref_rot_expand = heading_inv_ref_rot.unsqueeze(-2).repeat((1, J, 1)).repeat_interleave(time_steps, 0) # 1 3 4 
    #     # ================ 
    #     local_ref_body_pos = ref_body_pos.view(B, time_steps, J, 3) - ref_root_pos.view(B, 1, 1, 3)  # preserves the body position
    #     local_ref_body_pos_obs = torch_utils.my_quat_rotate(heading_inv_rot_expand.view(-1, 4), local_ref_body_pos.view(-1, 3))
    #     local_ref_body_vel_obs = torch_utils.my_quat_rotate(heading_inv_rot_expand.view(-1, 4), ref_body_vel.view(-1, 3))
    #     # ================
    #     obs.append(local_ref_body_pos_obs.view(B, time_steps, -1))  # 1 * timestep * J * 3
    #     obs.append(local_ref_body_vel_obs.view(B, time_steps, -1))  # timestep  * J * 3
    #     obs = torch.cat(obs, dim=-1).view(B, -1)
    #     print('ref_root_pos', ref_root_pos.shape)
    #     print('ref_body_pos', ref_body_pos.shape)
    #     print('ref_body_vel', ref_body_vel.shape)
    #     print('local_ref_body_pos_obs', local_ref_body_pos_obs.shape)
    #     print('local_ref_body_vel_obs', local_ref_body_vel_obs.shape)``
    #     print('obs', obs.shape)
    #     return obs 


    # =================== 计算初始的观测值 ===================
    def compute_self_and_task_obs(self, motion_step_counter, quat, data, virtual_xyz_pos):
        """ Computes observations
        """
        # 偏置
        if 1:
            self.motion_start_times = 0
        else: 
            self.motion_start_times = self._motion_lib.sample_time(self.motion_ids)   
        motion_times = torch.tensor((motion_step_counter + 1) * self.motion_push_dt  +  self.motion_start_times) # next frames so +1
        motion_res = self._get_state_from_motionlib_cache(self.motion_ids, motion_times, offset=self.offset)
        ##### ref motion properties   这都是参考能拿到的
        ref_body_pos                = motion_res["rg_pos"].clone()        # [num_envs, num_markers, 3] 
        ref_body_pos_extend         = motion_res["rg_pos_t"].clone()         # 1 23 3
        ref_body_vel_subset         = motion_res["body_vel"].clone()         # [num_envs, num_markers, 3]
        ref_body_vel                = ref_body_vel_subset.clone() 
        ref_body_vel_extend         = motion_res["body_vel_t"].clone()       # [num_envs, num_markers, 3]
        ref_body_rot                = motion_res["rb_rot"].clone()           # [num_envs, num_markers, 4]
        ref_body_rot_extend         = motion_res["rg_rot_t"].clone()         # [num_envs, num_markers, 4]
        ref_body_ang_vel            = motion_res["body_ang_vel"].clone()     # [num_envs, num_markers, 3]
        ref_body_ang_vel_extend     = motion_res["body_ang_vel_t"].clone()   # [num_envs, num_markers, 3]
        ref_joint_pos               = motion_res["dof_pos"].clone()          # [num_envs, num_dofs]
        ref_joint_vel               = motion_res["dof_vel"].clone()          # [num_envs, num_dofs]
        ref_root_pos                = ref_body_pos_extend[:,0,:].clone()     # 这个应该是本体的root pos 
        ref_root_rot                = ref_body_rot_extend[:,0,:].clone()
        ###################h2o 虚拟关节真实情况下的全局位置坐标#####################
        root_pos = torch.tensor(data.qpos[:3], dtype=torch.float32).unsqueeze(0)  # Shape: [1, 3]
        # root_rot = torch.tensor(data.qpos[3:7], dtype=torch.float32).unsqueeze(0)  # Shape: [1, 4]
        # print("root_pos",root_rot)
        body_pos_subset = torch.tensor([data.xpos[body_id] for body_id in self._track_bodies_extend_id],
        dtype=torch.float32
        ).unsqueeze(0)  # Shape: [1, J, 3], where J is len(self._track_bodies_extend_id) 试试用xpos和qpos到底有什么区别

        # print("body_pos_subset",body_pos_subset) #真实的body_pos 3*3
        ###################h2o#####################

        # import ipdb; ipdb.set_trace()
        root_rot = (torch.from_numpy(quat).unsqueeze(0).to(torch.double)).clone()  # 这个root的顺序是xyzw 和直接拿没有啥区别
        # print(root_rot)
        ref_rb_pos_subset   = (ref_body_pos_extend[:, self._track_bodies_extend_id]).clone() #133
        # print("ref_rb_pos_subset",ref_rb_pos_subset) #133
        ref_body_vel_subset = (ref_body_vel_extend[:, self._track_bodies_extend_id]).clone() 
        
        time_steps = 1
        ### obs 
        task_obs_buff = self.compute_imitation_observations_teleop_max_local(root_pos, root_rot, body_pos_subset, ref_rb_pos_subset, ref_body_vel_subset, time_steps) # 改成root_pos 不用参考
        if not hasattr(self, "frame_counter"):
            self.frame_counter = 0
        if not hasattr(self, "task_obs_seq"):
            # 这里可以直接复制 gym 中的 task_obs 序列
            self.task_obs_seq = torch.tensor(
                [
                  [-0.0307, -0.0494, -0.1318, -0.0389, -0.0034, -0.1299, -0.0223, -0.0122,
         -0.0729,  0.1594,  0.2015, -0.1911,  0.1634, -0.2753, -0.1961,  0.0460,
         -0.0241,  0.6739, -0.0147, -0.0395,  0.0318,  0.0942, -0.0839,  0.0018,
          0.0143, -0.1245,  0.0074],

[-0.0180, -0.0514, -0.1114, -0.0320,  0.0123, -0.1239, -0.0529, -0.0061,
         -0.0587,  0.1640,  0.2021, -0.1824,  0.1671, -0.2794, -0.1864,  0.0519,
         -0.0277,  0.6836, -0.0315, -0.0233,  0.0223,  0.0865, -0.0856, -0.0045,
          0.0110, -0.1286,  0.0025],

[-0.0049, -0.0363, -0.0907, -0.0149,  0.0242, -0.1066, -0.0753,  0.0064,
         -0.0401,  0.1665,  0.2035, -0.1705,  0.1652, -0.2870, -0.1726,  0.0557,
         -0.0330,  0.6974, -0.0427, -0.0093,  0.0146,  0.0751, -0.0895, -0.0106,
          0.0057, -0.1327, -0.0019],

[ 0.0091, -0.0252, -0.0703,  0.0030,  0.0376, -0.0837, -0.0885,  0.0200,
         -0.0187,  0.1777,  0.1941, -0.1527,  0.1541, -0.2970, -0.1556,  0.0570,
         -0.0380,  0.7148, -0.0419, -0.0034,  0.0114,  0.0595, -0.0943, -0.0153,
         -0.0019, -0.1361, -0.0047],

[ 0.0160, -0.0077, -0.0445,  0.0155,  0.0329, -0.0591, -0.1004,  0.0304,
          0.0055,  0.1833,  0.1902, -0.1322,  0.1516, -0.3016, -0.1359,  0.0592,
         -0.0411,  0.7348, -0.0406,  0.0016,  0.0088,  0.0479, -0.0959, -0.0196,
         -0.0065, -0.1391, -0.0072],

[ 0.0133,  0.0031, -0.0224,  0.0281,  0.0240, -0.0295, -0.1096,  0.0384,
          0.0293,  0.1904,  0.1852, -0.1114,  0.1483, -0.3071, -0.1161,  0.0617,
         -0.0443,  0.7548, -0.0393,  0.0072,  0.0070,  0.0385, -0.0956, -0.0229,
         -0.0132, -0.1414, -0.0089],

[ 1.2215e-02,  2.8814e-03, -1.0801e-04,  3.2690e-02,  1.2768e-02,
         -5.9294e-03, -1.1355e-01,  3.6578e-02,  5.0802e-02,  1.9656e-01,
          1.8065e-01, -8.9404e-02,  1.4953e-01, -3.0847e-01, -9.6535e-02,
          6.3683e-02, -4.5766e-02,  7.7489e-01, -4.2728e-02,  1.6538e-02,
          4.7575e-03,  3.6431e-02, -9.1149e-02, -2.5508e-02, -1.7883e-02,
         -1.4294e-01, -1.0162e-02],

[ 0.0093, -0.0059,  0.0160,  0.0343,  0.0047,  0.0102, -0.1113,  0.0288,
          0.0698,  0.2034,  0.1748, -0.0669,  0.1497, -0.3091, -0.0772,  0.0645,
         -0.0468,  0.7949, -0.0488,  0.0279,  0.0022,  0.0371, -0.0850, -0.0277,
         -0.0228, -0.1441, -0.0111],

[-9.9503e-03,  6.2453e-03,  2.3800e-02,  4.6107e-02,  6.6781e-04,
          2.3905e-02, -1.0287e-01,  1.8654e-02,  8.3680e-02,  1.9031e-01,
          1.8941e-01, -5.1627e-02,  1.5905e-01, -3.0491e-01, -6.0301e-02,
          6.3986e-02, -4.8391e-02,  8.1180e-01, -5.8272e-02,  4.1294e-02,
         -3.9677e-05,  4.0941e-02, -7.5203e-02, -2.9121e-02, -3.1061e-02,
         -1.4245e-01, -1.1414e-02],

[-0.0265,  0.0103,  0.0297,  0.0527, -0.0055,  0.0354, -0.0909,  0.0079,
          0.0942,  0.1784,  0.2011, -0.0385,  0.1660, -0.3012, -0.0461,  0.0624,
         -0.0495,  0.8261, -0.0663,  0.0521, -0.0017,  0.0443, -0.0648, -0.0304,
         -0.0402, -0.1398, -0.0116],

[-0.0349,  0.0069,  0.0364,  0.0504, -0.0115,  0.0436, -0.0769, -0.0015,
          0.1025,  0.1711,  0.2062, -0.0267,  0.1683, -0.2999, -0.0343,  0.0595,
         -0.0503,  0.8383, -0.0709,  0.0582, -0.0019,  0.0465, -0.0536, -0.0316,
         -0.0514, -0.1348, -0.0117],

[-0.0397,  0.0012,  0.0423,  0.0450, -0.0159,  0.0479, -0.0620, -0.0090,
          0.1094,  0.1667,  0.2086, -0.0163,  0.1680, -0.2996, -0.0243,  0.0567,
         -0.0521,  0.8487, -0.0695,  0.0585, -0.0009,  0.0469, -0.0433, -0.0328,
         -0.0646, -0.1274, -0.0120],

[-4.2508e-02, -6.9330e-03,  4.1618e-02,  4.0877e-02, -1.7200e-02,
          5.1614e-02, -4.7272e-02, -1.4387e-02,  1.1377e-01,  1.6249e-01,
          2.1018e-01, -8.8642e-03,  1.6774e-01, -2.9931e-01, -1.7586e-02,
          5.3875e-02, -5.4470e-02,  8.5584e-01, -6.5376e-02,  5.5460e-02,
          8.2230e-04,  4.6735e-02, -3.3170e-02, -3.4138e-02, -7.7928e-02,
         -1.1904e-01, -1.2467e-02],

[-0.0421, -0.0106,  0.0418,  0.0341, -0.0168,  0.0517, -0.0348, -0.0190,
          0.1161,  0.1604,  0.2101, -0.0035,  0.1632, -0.3009, -0.0139,  0.0491,
         -0.0583,  0.8604, -0.0566,  0.0473,  0.0030,  0.0476, -0.0253, -0.0357,
         -0.0905, -0.1085, -0.0137],

[-4.1215e-02, -1.5374e-02,  4.2392e-02,  2.5222e-02, -1.8949e-02,
          5.1002e-02, -2.2998e-02, -2.2754e-02,  1.1694e-01,  1.5868e-01,
          2.0949e-01, -2.0611e-04,  1.5840e-01, -3.0253e-01, -1.1940e-02,
          4.3280e-02, -6.1141e-02,  8.6301e-01, -4.8270e-02,  3.8784e-02,
          4.9656e-03,  5.0055e-02, -1.8280e-02, -3.7083e-02, -1.0110e-01,
         -9.8543e-02, -1.5097e-02],

[-0.0402, -0.0192,  0.0399,  0.0159, -0.0201,  0.0499, -0.0147, -0.0243,
          0.1167,  0.1616,  0.2051,  0.0013,  0.1483, -0.3070, -0.0110,  0.0351,
         -0.0624,  0.8641, -0.0404,  0.0302,  0.0067,  0.0552, -0.0138, -0.0382,
         -0.1095, -0.0879, -0.0166],

[-3.7262e-02, -2.5124e-02,  3.9417e-02,  7.6579e-03, -2.1095e-02,
          4.6927e-02, -6.6663e-03, -2.8016e-02,  1.1497e-01,  1.5795e-01,
          2.0576e-01,  7.0530e-04,  1.4763e-01, -3.0683e-01, -1.2243e-02,
          3.0272e-02, -6.3331e-02,  8.6323e-01, -3.5998e-02,  2.1493e-02,
          8.5058e-03,  6.3616e-02, -9.8813e-03, -3.8485e-02, -1.1042e-01,
         -8.3611e-02, -1.7395e-02],

[-3.4443e-02, -2.9165e-02,  3.7989e-02, -1.3251e-03, -2.1006e-02,
          4.1287e-02,  7.2166e-04, -3.1992e-02,  1.1196e-01,  1.5340e-01,
          2.0672e-01, -1.4919e-03,  1.4808e-01, -3.0637e-01, -1.5191e-02,
          2.6582e-02, -6.4755e-02,  8.6080e-01, -3.2805e-02,  1.3294e-02,
          1.0324e-02,  7.3509e-02, -6.6953e-03, -3.8255e-02, -1.0878e-01,
         -8.1200e-02, -1.7831e-02],

[-0.0327, -0.0287,  0.0359, -0.0084, -0.0200,  0.0345,  0.0042, -0.0366,
          0.1080,  0.1541,  0.2045, -0.0041,  0.1433, -0.3083, -0.0192,  0.0212,
         -0.0664,  0.8572, -0.0349,  0.0085,  0.0125,  0.0860, -0.0081, -0.0358,
         -0.1014, -0.0823, -0.0161],

[-0.0313, -0.0290,  0.0338, -0.0129, -0.0209,  0.0279,  0.0066, -0.0413,
          0.1038,  0.1515,  0.2043, -0.0072,  0.1431, -0.3085, -0.0236,  0.0165,
         -0.0680,  0.8532, -0.0403,  0.0044,  0.0143,  0.0993, -0.0092, -0.0326,
         -0.0907, -0.0862, -0.0137],

[-0.0291, -0.0267,  0.0330, -0.0173, -0.0188,  0.0217,  0.0058, -0.0450,
          0.1003,  0.1517,  0.2011, -0.0098,  0.1392, -0.3116, -0.0271,  0.0112,
         -0.0702,  0.8499, -0.0517,  0.0036,  0.0155,  0.1136, -0.0136, -0.0278,
         -0.0771, -0.0917, -0.0098],

[-0.0260, -0.0269,  0.0330, -0.0192, -0.0126,  0.0171,  0.0054, -0.0485,
          0.0971,  0.1473,  0.2012, -0.0127,  0.1413, -0.3113, -0.0307,  0.0077,
         -0.0726,  0.8467, -0.0703,  0.0046,  0.0151,  0.1294, -0.0166, -0.0219,
         -0.0581, -0.0996, -0.0052],

[-2.4384e-02, -2.7199e-02,  3.1893e-02, -2.1717e-02, -6.2209e-03,
          9.2151e-03,  6.3189e-03, -5.2574e-02,  9.3215e-02,  1.4287e-01,
          2.0114e-01, -1.6522e-02,  1.4156e-01, -3.1087e-01, -3.4853e-02,
          3.8086e-03, -7.4802e-02,  8.4288e-01, -9.2388e-02,  7.1960e-03,
          1.3695e-02,  1.4574e-01, -2.0446e-02, -1.5455e-02, -3.7571e-02,
         -1.0763e-01, -7.8053e-05],

[-1.0494e-02, -3.1904e-02,  3.4626e-02, -2.6910e-02, -1.7832e-03,
          2.6063e-03,  4.6017e-03, -5.5692e-02,  9.0629e-02,  1.5298e-01,
          1.9623e-01, -1.5838e-02,  1.3596e-01, -3.1471e-01, -3.8046e-02,
          6.4728e-04, -7.6747e-02,  8.4032e-01, -1.1789e-01,  1.2022e-02,
          9.4280e-03,  1.6313e-01, -2.5322e-02, -8.5081e-03, -1.3976e-02,
         -1.1369e-01,  4.6706e-03],

[-0.0077, -0.0347,  0.0330, -0.0283,  0.0033, -0.0045,  0.0048, -0.0590,
          0.0874,  0.1503,  0.1967, -0.0179,  0.1375, -0.3153, -0.0417, -0.0019,
         -0.0795,  0.8371, -0.1399,  0.0138,  0.0046,  0.1806, -0.0275, -0.0019,
          0.0120, -0.1185,  0.0088],

[-0.0254, -0.0359,  0.0246, -0.0235,  0.0060, -0.0073,  0.0056, -0.0617,
          0.0840,  0.1277,  0.2033, -0.0245,  0.1462, -0.3132, -0.0452, -0.0039,
         -0.0838,  0.8336, -0.1549,  0.0120, -0.0013,  0.1976, -0.0279,  0.0040,
          0.0398, -0.1196,  0.0115],

[-0.0336, -0.0352,  0.0197, -0.0219,  0.0034, -0.0087,  0.0029, -0.0643,
          0.0812,  0.1162,  0.2044, -0.0288,  0.1496, -0.3135, -0.0481, -0.0047,
         -0.0868,  0.8308, -0.1569,  0.0070, -0.0080,  0.2129, -0.0296,  0.0081,
          0.0664, -0.1172,  0.0120],

[-3.6181e-02, -3.3686e-02,  1.9102e-02, -2.2790e-02,  3.6012e-03,
         -1.0410e-02, -6.9885e-04, -6.6761e-02,  7.9709e-02,  1.0874e-01,
          2.0417e-01, -3.1050e-02,  1.5270e-01, -3.1370e-01, -4.9671e-02,
         -4.3629e-03, -8.9087e-02,  8.2937e-01, -1.5250e-01, -9.1624e-04,
         -1.5022e-02,  2.2769e-01, -3.0520e-02,  1.1244e-02,  9.3269e-02,
         -1.1278e-01,  1.1261e-02],

[-0.0376, -0.0329,  0.0183, -0.0230,  0.0009, -0.0116, -0.0012, -0.0707,
          0.0777,  0.1012,  0.2050, -0.0339,  0.1574, -0.3131, -0.0520, -0.0018,
         -0.0924,  0.8274, -0.1366, -0.0159, -0.0248,  0.2431, -0.0287,  0.0103,
          0.1203, -0.1040,  0.0063],

[-3.3508e-02, -3.0860e-02,  1.7593e-02, -2.6280e-02, -1.9072e-03,
         -1.3894e-02, -3.4458e-03, -7.2168e-02,  7.5805e-02,  9.7670e-02,
          2.0643e-01, -3.5980e-02,  1.6050e-01, -3.1328e-01, -5.3792e-02,
         -1.1577e-03, -9.4450e-02,  8.2547e-01, -1.2179e-01, -3.1489e-02,
         -3.6117e-02,  2.5987e-01, -2.5749e-02,  7.9716e-03,  1.4758e-01,
         -9.4586e-02,  1.2637e-04],

[-0.0206, -0.0292,  0.0192, -0.0336, -0.0087, -0.0143, -0.0092, -0.0698,
          0.0744,  0.1030,  0.2086, -0.0360,  0.1601, -0.3157, -0.0544, -0.0045,
         -0.0943,  0.8240, -0.1095, -0.0482, -0.0505,  0.2795, -0.0214,  0.0027,
          0.1750, -0.0846, -0.0087],

[-0.0163, -0.0341,  0.0186, -0.0392, -0.0103, -0.0183, -0.0089, -0.0686,
          0.0718,  0.0982,  0.2068, -0.0394,  0.1655, -0.3138, -0.0567, -0.0025,
         -0.0950,  0.8214, -0.1030, -0.0642, -0.0672,  0.3025, -0.0134, -0.0050,
          0.2036, -0.0735, -0.0192],

[-2.0098e-02, -3.9331e-02,  1.4528e-02, -4.3161e-02, -8.8250e-03,
         -2.4819e-02, -8.3984e-03, -6.8613e-02,  6.8686e-02,  9.3129e-02,
          2.0057e-01, -4.4393e-02,  1.6693e-01, -3.1342e-01, -5.9917e-02,
          4.5777e-04, -9.5832e-02,  8.1814e-01, -1.0081e-01, -7.7397e-02,
         -8.5078e-02,  3.2695e-01, -1.0388e-02, -1.3870e-02,  2.3109e-01,
         -6.6242e-02, -3.0472e-02],

[-0.0247, -0.0388,  0.0111, -0.0444, -0.0066, -0.0302, -0.0081, -0.0683,
          0.0663,  0.0861,  0.2011, -0.0486,  0.1736, -0.3117, -0.0619,  0.0045,
         -0.0959,  0.8157, -0.0980, -0.0882, -0.1029,  0.3527, -0.0055, -0.0249,
          0.2599, -0.0577, -0.0426],

[-0.0280, -0.0414,  0.0087, -0.0441, -0.0055, -0.0324, -0.0091, -0.0678,
          0.0649,  0.0794,  0.2015, -0.0518,  0.1805, -0.3096, -0.0629,  0.0080,
         -0.0962,  0.8141, -0.0903, -0.0986, -0.1196,  0.3771, -0.0016, -0.0363,
          0.2890, -0.0488, -0.0546],

[-0.0303, -0.0414,  0.0069, -0.0429, -0.0029, -0.0338, -0.0105, -0.0685,
          0.0634,  0.0748,  0.2009, -0.0546,  0.1847, -0.3085, -0.0639,  0.0090,
         -0.0967,  0.8126, -0.0739, -0.1075, -0.1340,  0.3992, -0.0039, -0.0485,
          0.3184, -0.0426, -0.0664],

[-3.9977e-02, -4.1056e-02,  3.6013e-03, -3.9498e-02, -6.9550e-04,
         -3.7641e-02, -9.2719e-03, -6.9945e-02,  6.1716e-02,  6.2889e-02,
          2.0071e-01, -5.8443e-02,  1.9152e-01, -3.0583e-01, -6.4964e-02,
          1.2166e-02, -9.6371e-02,  8.1094e-01, -4.3509e-02, -1.1742e-01,
         -1.4521e-01,  4.1749e-01, -1.0559e-02, -6.0974e-02,  3.4941e-01,
         -3.7326e-02, -7.7537e-02],

[-0.0528, -0.0434, -0.0013, -0.0337, -0.0012, -0.0352, -0.0071, -0.0701,
          0.0608,  0.0440,  0.2011, -0.0621,  0.2054, -0.2990, -0.0654,  0.0183,
         -0.0960,  0.8099, -0.0037, -0.1278, -0.1549,  0.4341, -0.0115, -0.0736,
          0.3818, -0.0256, -0.0884],

[-0.0385, -0.0470, -0.0019, -0.0351, -0.0055, -0.0350, -0.0065, -0.0682,
          0.0603,  0.0504,  0.1998, -0.0627,  0.2105, -0.2980, -0.0660,  0.0221,
         -0.0945,  0.8093,  0.0534, -0.1376, -0.1602,  0.4463, -0.0207, -0.0860,
          0.4177, -0.0188, -0.0980],

[-0.0313, -0.0549, -0.0039, -0.0348, -0.0105, -0.0362, -0.0026, -0.0656,
          0.0592,  0.0501,  0.1982, -0.0646,  0.2170, -0.2960, -0.0671,  0.0265,
         -0.0933,  0.8081,  0.1134, -0.1456, -0.1643,  0.4582, -0.0320, -0.0980,
          0.4550, -0.0140, -0.1069],

[-0.0406, -0.0616, -0.0091, -0.0320, -0.0127, -0.0395,  0.0057, -0.0619,
          0.0573,  0.0362,  0.1954, -0.0688,  0.2282, -0.2914, -0.0688,  0.0335,
         -0.0927,  0.8061,  0.1798, -0.1510, -0.1659,  0.4691, -0.0454, -0.1092,
          0.4956, -0.0119, -0.1145],

[-0.0448, -0.0705, -0.0146, -0.0312, -0.0186, -0.0419,  0.0136, -0.0577,
          0.0546,  0.0287,  0.1927, -0.0729,  0.2377, -0.2871, -0.0713,  0.0394,
         -0.0910,  0.8035,  0.2479, -0.1507, -0.1652,  0.4813, -0.0571, -0.1187,
          0.5396, -0.0104, -0.1201],

[-0.0473, -0.0778, -0.0208, -0.0354, -0.0217, -0.0498,  0.0187, -0.0535,
          0.0520,  0.0271,  0.1897, -0.0767,  0.2429, -0.2857, -0.0739,  0.0441,
         -0.0889,  0.8007,  0.3150, -0.1498, -0.1633,  0.4936, -0.0737, -0.1275,
          0.5855, -0.0152, -0.1247],

[-0.0383, -0.0741, -0.0252, -0.0408, -0.0299, -0.0577,  0.0250, -0.0483,
          0.0485,  0.0399,  0.1912, -0.0797,  0.2431, -0.2886, -0.0777,  0.0489,
         -0.0873,  0.7971,  0.3796, -0.1450, -0.1574,  0.5063, -0.0965, -0.1316,
          0.6348, -0.0316, -0.1245],

[-0.0369, -0.0781, -0.0340, -0.0411, -0.0358, -0.0651,  0.0341, -0.0425,
          0.0433,  0.0420,  0.1910, -0.0850,  0.2498, -0.2859, -0.0832,  0.0553,
         -0.0855,  0.7918,  0.4474, -0.1299, -0.1497,  0.5206, -0.1105, -0.1333,
          0.6842, -0.0370, -0.1221],

[-0.0463, -0.0868, -0.0441, -0.0356, -0.0405, -0.0718,  0.0447, -0.0363,
          0.0378,  0.0301,  0.1855, -0.0922,  0.2621, -0.2795, -0.0890,  0.0642,
         -0.0844,  0.7860,  0.5169, -0.1041, -0.1385,  0.5357, -0.1217, -0.1300,
          0.7333, -0.0379, -0.1151],

[-0.0467, -0.0911, -0.0539, -0.0302, -0.0460, -0.0773,  0.0552, -0.0306,
          0.0329,  0.0230,  0.1838, -0.0978,  0.2777, -0.2698, -0.0947,  0.0761,
         -0.0822,  0.7809,  0.5892, -0.0611, -0.1232,  0.5520, -0.1237, -0.1201,
          0.7776, -0.0232, -0.1028],

[-0.0392, -0.0883, -0.0577, -0.0260, -0.0531, -0.0824,  0.0579, -0.0282,
          0.0294,  0.0219,  0.1839, -0.1017,  0.2947, -0.2602, -0.0993,  0.0911,
         -0.0792,  0.7770,  0.6601, -0.0101, -0.1058,  0.5685, -0.1246, -0.1068,
          0.8188, -0.0046, -0.0878],

[-0.0312, -0.0780, -0.0546, -0.0225, -0.0472, -0.0764,  0.0571, -0.0317,
          0.0286,  0.0200,  0.1863, -0.1031,  0.3195, -0.2418, -0.1017,  0.1112,
         -0.0745,  0.7755,  0.7264,  0.0628, -0.0827,  0.5874, -0.1091, -0.0832,
          0.8449,  0.0382, -0.0656],

[-0.0247, -0.0676, -0.0487, -0.0220, -0.0377, -0.0662,  0.0542, -0.0402,
          0.0306,  0.0230,  0.1916, -0.1023,  0.3409, -0.2258, -0.1015,  0.1300,
         -0.0676,  0.7763,  0.7852,  0.1370, -0.0586,  0.6066, -0.0931, -0.0573,
          0.8637,  0.0798, -0.0423],
  # 第2帧
                
                ],
                dtype=torch.float32
            )

        # 获取当前帧
        frame_idx = self.frame_counter % len(self.task_obs_seq)
        task_obs_buff = self.task_obs_seq[frame_idx].unsqueeze(0)  # shape: [1, obs_dim]

        # 更新计数器
        self.frame_counter += 1
        B=1
        # 复制 batch 维度
        # task_obs_buff = self.task_obs_seq.unsqueeze(0).repeat(B, 1)  # shape: (B, obs_dim)

        # task_obs_buff = self.compute_imitation_observations_teleop_max_local_match_h2o(root_pos, root_rot, body_pos_subset, ref_rb_pos_subset, ref_body_vel_subset,  self.cfg.motion.num_traj_samples , ref_episodic_offset = self.ref_episodic_offset)
        task_obs = task_obs_buff.clone()
        # print("task_obs",task_obs) 
        # 绘制ref_pos的位置 
        ## ============= 用于task pos的可视化 ================
        # a = ref_root_pos 
        # x,y,z = a[0,:]   
        x,y,z = 0,0,1.1
        # x,y,z = virtual_xyz_pos[0], virtual_xyz_pos[1], virtual_xyz_pos[2]
        data.qpos[-9:-6] = [task_obs[0,9] + x,task_obs[0,10] + y,task_obs[0,11] + z] #hand
        data.qpos[-6:-3] = [task_obs[0,12] + x,task_obs[0,13] + y,task_obs[0,14] + z] #hand
        data.qpos[-3:  ] = [task_obs[0,15] + x,task_obs[0,16] + y,task_obs[0,17] + z]#head

        # 尝试轨迹直接给成默认值  8.21试过但是感觉只改变了可视化 对于于实际控制没有变化 所以这个东西更多是用来看真正的task_obs到底飞没飞
        # data.qpos[-9:-6] = [0.32,0.21,1.20] #hand
        # data.qpos[-6:-3] = [0.32 ,-0.21, 1.2] #hand0
        # data.qpos[-3:  ] = [0,0,1.85] #head
        # print("data.qpos" ,data.qpos) # 这玩意为啥是维度是35 7 + 19 + 3*3
        # print('data qpos shape:', data.qpos.shape)
        # print("data.xpos",data.xpos)
        # print("data.xpos shape",data.xpos.shape)
        # data.qpos[-9:-6] = [ref_rb_pos_subset[0,0,0],ref_rb_pos_subset[0,0,1],ref_rb_pos_subset[0,0,2]]
        # data.qpos[-6:-3] = [ref_rb_pos_subset[0,1,0],ref_rb_pos_subset[0,1,1],ref_rb_pos_subset[0,1,2]]
        # data.qpos[-3:  ] = [ref_rb_pos_subset[0,2,0],ref_rb_pos_subset[0,2,1],ref_rb_pos_subset[0,2,2]]
        robot = Sim2simCfg()
        r_action = ref_joint_pos - robot.robot_config.default_angles

        return task_obs_buff.squeeze() , r_action.squeeze().numpy() / 0.025


    def quaternion_transform(self, q1, q2):

        # 计算 q1 的逆四元数（共轭四元数）
        q1_inv = torch.cat((-q1[..., :3], q1[..., -1:]), dim=-1)

        # 计算变换四元数：q_transform = q2 * q1_inv
        q_transform = self.quaternion_multiply(q2, q1_inv)

        return q_transform

    def quaternion_multiply(self, q1, q2):
        """
        四元数乘法。

        参数:
            q1 (torch.Tensor): 第一个四元数，形状为 (..., 4)。
            q2 (torch.Tensor): 第二个四元数，形状为 (..., 4)。

        返回:
            torch.Tensor: 四元数乘法的结果，形状与输入相同。
        """
        x1, y1, z1, w1 = torch.unbind(q1, dim=-1)
        x2, y2, z2, w2 = torch.unbind(q2, dim=-1)

        w = w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2
        x = w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2
        y = w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2
        z = w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2

        return torch.stack((x, y, z, w), dim=-1)


    def _resample_motion_times(self, motion_step_counter):

        # self.motion_ids[env_ids] = self._motion_lib.sample_motions(len(env_ids))
        # self.motion_ids[env_ids] = torch.randint(0, self._motion_lib._num_unique_motions, (len(env_ids),), device=self.device)
        # print(self.motion_ids[:10])
        self.motion_len = self._motion_lib.get_motion_length(self.motion_ids)
        # print(self.motion_len)
        # self.env_origins_init_3Doffset[env_ids, :2] = torch_rand_float(-1., 1., (len(env_ids), 2), device=self.device) # xy position within 1m of the center
        if 1:
            self.motion_start_times = 0
        else: 
            self.motion_start_times = self._motion_lib.sample_time(self.motion_ids)   
        # self.motion_start_times[env_ids] = self._motion_lib.sample_time(self.motion_ids[env_ids])
        motion_times = torch.tensor((motion_step_counter + 1) * self.motion_push_dt + self.motion_start_times) # next frames so +1
        # motion_res = self._get_state_from_motionlib_cache(self.motion_ids, motion_times, offset= offset)
        motion_res = self._get_state_from_motionlib_cache(self.motion_ids, motion_times, offset = self.offset)

    def reset_root_states(self, data):
        motion_step_counter = 0
        if 1:
            self.motion_start_times = 0
        else: 
            self.motion_start_times = self._motion_lib.sample_time(self.motion_ids)   
        motion_times = torch.tensor((motion_step_counter + 1) * self.motion_push_dt  +  self.motion_start_times) # next frames so +1
        motion_res = self._get_state_from_motionlib_cache(self.motion_ids, motion_times, offset=self.offset)

        data.qpos[:3] = motion_res['root_pos'].clone()
        data.qpos[3:7] = self.utils_xyzw_to_wxyz(motion_res['root_rot'].squeeze().numpy())
        data.qpos[7:26] = motion_res["dof_pos"].clone() 
        data.qvel[:3] = motion_res['root_vel'].clone()
        data.qvel[3:6] = motion_res['root_ang_vel'].clone()
        data.qvel[7:26] = motion_res["dof_vel"].clone()


    def utils_xyzw_to_wxyz(self, quat):
        return_quat = np.zeros(4)
        return_quat[0],return_quat[1],return_quat[2],return_quat[3] = quat[3],quat[0],quat[1],quat[2]
        return return_quat

    def mimic_dof_joint(self, data, motion_step_counter):
        if 1:
            self.motion_start_times = 0
        else: 
            self.motion_start_times = self._motion_lib.sample_time(self.motion_ids)   
        motion_times = torch.tensor((motion_step_counter + 1) * self.motion_push_dt  +  self.motion_start_times) # next frames so +1
        motion_res = self._get_state_from_motionlib_cache(self.motion_ids, motion_times, offset=self.offset)

        # data.qpos[:3] = motion_res['root_pos']
        # data.qpos[3:7] = self.utils_xyzw_to_wxyz(motion_res['root_rot'].squeeze().numpy())
        # data.qpos[7:26] = motion_res["dof_pos"] 
        # data.qvel[:3] = motion_res['root_vel']
        # data.qvel[3:6] = motion_res['root_ang_vel']
        # data.qvel[7:26] = motion_res["dof_vel"]

        robot = Sim2simCfg()
        return motion_res["dof_pos"] - robot.robot_3config.default_angles





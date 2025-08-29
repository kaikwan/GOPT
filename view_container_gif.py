from packing3d import (
    Attitude,
    Container,
    Display,
    Item,
    PackingProblem,
    Position,
    Transform,
)
import numpy as np
import pickle

tote_dims = [26, 51, 34]

obj_bbox_to_asset_path = {
    (22, 17, 8): "/home/henri/henri_ws/prl_cp/GCULab/gcu_objects/YCB/Axis_Aligned_Physics/003_cracker_box.usd",
    (18, 10, 5): "/home/henri/henri_ws/prl_cp/GCULab/gcu_objects/YCB/Axis_Aligned_Physics/004_sugar_box.usd",
    (21, 10, 9): "/home/henri/henri_ws/prl_cp/GCULab/gcu_objects/YCB/Axis_Aligned_Physics/036_wood_block.usd",
}

import os
import sys
curr_path = os.path.dirname(os.path.abspath(__file__))
parent_path = os.path.dirname(curr_path)  
sys.path.append(parent_path) 

import random 

import gymnasium as gym
import torch
from tianshou.utils.net.common import ActorCritic

from ts_train import build_net
import arguments
from tools import *
from mycollector import PackCollector
from masked_ppo import MaskedPPOPolicy


obj_bbox_to_asset_path = {
    (22, 17, 8): "/home/henri/henri_ws/prl_cp/GCULab/gcu_objects/YCB/Axis_Aligned_Physics/003_cracker_box.usd",
    (18, 10, 5): "/home/henri/henri_ws/prl_cp/GCULab/gcu_objects/YCB/Axis_Aligned_Physics/004_sugar_box.usd",
    (21, 10, 9): "/home/henri/henri_ws/prl_cp/GCULab/gcu_objects/YCB/Axis_Aligned_Physics/036_wood_block.usd",
}

import trimesh
from scipy.ndimage import binary_fill_holes
from pxr import UsdGeom

def find_meshes(prim):
    meshes = []
    if prim.IsA(UsdGeom.Mesh):
        meshes.append(UsdGeom.Mesh(prim))
    for child in prim.GetChildren():
        meshes.extend(find_meshes(child))
    return meshes

def compute_mesh_bbox(mesh):
    """Compute the l, w, h bounding box of a mesh."""
    points_attr = mesh.GetPointsAttr()
    points = torch.tensor(points_attr.Get(), dtype=torch.float32)
    min_coords = torch.min(points, dim=0).values
    max_coords = torch.max(points, dim=0).values
    bbox = max_coords - min_coords
    bbox = bbox[[2, 0, 1]]  # Reorder to (l, w, h)
    return bbox

def usdmesh_to_trimesh(mesh: UsdGeom.Mesh) -> trimesh.Trimesh:
    """Converts a UsdGeom.Mesh to a Trimesh object."""
    points_attr = mesh.GetPointsAttr()
    vertices = np.array(points_attr.Get(), dtype=np.float32)

    face_vertex_counts = mesh.GetFaceVertexCountsAttr().Get()
    face_vertex_indices = mesh.GetFaceVertexIndicesAttr().Get()
    assert all(c == 3 for c in face_vertex_counts), "Only triangle faces supported"
    faces = np.array(face_vertex_indices, dtype=np.int32).reshape(-1, 3)

    return trimesh.Trimesh(vertices=vertices, faces=faces, process=False)

def compute_voxelized_geometry(mesh, bbox_size, voxel_size=1.0, padding_factor=1.15):
    """
    Voxelize the mesh solidly into a 3D grid that fits the specified bbox size (X, Y, Z).
    """
    tri_mesh = usdmesh_to_trimesh(mesh)
    if not tri_mesh.is_watertight:
        tri_mesh.fill_holes()

    # Apply padding to bbox size
    padded_bbox = np.array(bbox_size * 2, dtype=np.float32) * padding_factor

    # Compute scaling factor to fit mesh into padded bbox
    mesh_size = tri_mesh.extents
    scale = np.min(padded_bbox / mesh_size)

    # Scale and center mesh within bbox
    tri_mesh = tri_mesh.copy()
    tri_mesh.apply_scale(scale)

    mesh_min, mesh_max = tri_mesh.bounds
    mesh_center = (mesh_min + mesh_max) / 2.0
    bbox_center = padded_bbox / 2.0
    tri_mesh.apply_translation(bbox_center - mesh_center)

    # Final voxel grid size (number of voxels in each axis)
    grid_size = np.ceil(padded_bbox / voxel_size).astype(int)

    # Voxelize mesh and fill solid interior
    voxelized = tri_mesh.voxelized(pitch=voxel_size)
    matrix = voxelized.matrix.astype(np.uint8)

    # Fill holes (solidify)
    filled = binary_fill_holes(matrix).astype(np.float32)

    # Pad/crop to exact size (Z, Y, X) from computed grid_size
    current_shape = np.array(filled.shape)
    target_shape = grid_size[::-1]  # reverse to Z, Y, X

    pad_amount = np.maximum(target_shape - current_shape, 0)
    pad_width = [(0, pad) for pad in pad_amount]
    filled_padded = np.pad(filled, pad_width, mode="constant", constant_values=0)

    # Crop if oversized
    filled_cropped = filled_padded[: target_shape[0], : target_shape[1], : target_shape[2]]

    return torch.from_numpy(filled_cropped).permute(2, 0, 1).float()  # Convert to (Z, Y, X) format

# Create obj_voxels by loading and voxelizing USD assets
obj_voxels = {}
mesh_properties_cache = {}

from pxr import Usd

for bbox, asset_path in obj_bbox_to_asset_path.items():
    if asset_path in mesh_properties_cache:
        vox = mesh_properties_cache[asset_path]
    else:
        # Load USD stage and find meshes
        stage = Usd.Stage.Open(asset_path)
        root_prim = stage.GetDefaultPrim()
        
        meshes = find_meshes(root_prim)
        if meshes:
            mesh = meshes[0]  # Use first mesh found
            computed_bbox = compute_mesh_bbox(mesh)
            vox = compute_voxelized_geometry(mesh, computed_bbox)
            mesh_properties_cache[asset_path] = vox
        else:
            # Fallback: create solid voxel from bbox if no mesh found
            vox = torch.ones(bbox, dtype=torch.float32)
    
    obj_voxels[bbox] = vox

def test(args):

    if args.cuda and torch.cuda.is_available():
        device = torch.device("cuda", args.device)
    else:
        device = torch.device("cpu")
        
    set_seed(args.seed, args.cuda, args.cuda_deterministic)

    test_data_file = "test_env2.pkl"

    test_data = torch.load(test_data_file)
    print("test_data: ", test_data)

    items = [
        Item(
            obj_voxels[tuple(i.tolist())],
            obj_bbox_to_asset_path[tuple(i.tolist())]
        )
        for i in test_data[0]
    ]



    display = Display(tote_dims)
    problem = PackingProblem(tote_dims, items)

    # environment
    test_env = gym.make(
        args.env.id, 
        container_size=args.env.container_size,
        enable_rotation=args.env.rot,
        load_test_data=True,
        data_name=test_data_file,
        data_type=args.env.box_type,
        item_set=args.env.box_size_set, 
        reward_type=args.train.reward_type,
        action_scheme=args.env.scheme,
        k_placement=args.env.k_placement,
        is_render=args.render,
        display=display,
        problem=problem
    )

    # network
    actor, critic = build_net(args, device)
    actor_critic = ActorCritic(actor, critic)

    optim = torch.optim.Adam(actor_critic.parameters(), lr=args.opt.lr, eps=args.opt.eps)
    
    # RL agent 
    dist = CategoricalMasked

    policy = MaskedPPOPolicy(
        actor=actor,
        critic=critic,
        optim=optim,
        dist_fn=dist,
        discount_factor=args.train.gamma,
        eps_clip=args.train.clip_param,
        advantage_normalization=False,
        vf_coef=args.loss.value,
        ent_coef=args.loss.entropy,
        gae_lambda=args.train.gae_lambda,
        action_space=test_env.action_space,
    )
    
    policy.eval()
    try:
        policy.load_state_dict(torch.load(args.ckp, map_location=device))
        # print(policy)
    except FileNotFoundError:
        print("No model found")
        exit()

    test_collector = PackCollector(policy, test_env)

    # Evaluation
    result = test_collector.collect(n_episode=args.test_episode, render=True)
    for i in range(args.test_episode):
        print(f"episode {i+1}\t => \tratio: {result['ratios'][i]:.4f} \t| total: {result['nums'][i]}")
    print('All cases have been done!')
    print('----------------------------------------------')
    print('average space utilization: %.4f'%(result['ratio']))
    print('average put item number: %.4f'%(result['num']))
    print("standard variance: %.4f"%(result['ratio_std']))
    

if __name__ == '__main__':
    registration_envs()
    args = arguments.get_args()
    args.train.algo = args.train.algo.upper()
    args.train.step_per_collect = args.train.num_processes * args.train.num_steps  

    if args.render:
        args.test_episode = 1  # for visualization

    args.seed = 5
    print(f"dimension: {args.env.container_size}")
    test(args)

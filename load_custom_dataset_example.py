#!/usr/bin/env python3
"""
Example script demonstrating how to load and use custom box datasets
with the GOPT packing environment.
"""

import os
import sys
import torch
import gymnasium as gym
import numpy as np

# Add the current directory to Python path to import local modules
curr_path = os.path.dirname(os.path.abspath(__file__))
sys.path.append(curr_path)

from tools import registration_envs
from envs.Packing.binCreator import LoadBoxCreator

def inspect_dataset(dataset_path: str) -> None:
    """
    Inspect a dataset file to understand its structure.
    
    Args:
        dataset_path: Path to the dataset file
    """
    print(f"\n=== Inspecting Dataset: {dataset_path} ===")
    
    if not os.path.exists(dataset_path):
        print(f"ERROR: Dataset file not found at {dataset_path}")
        return
    
    try:
        dataset = torch.load(dataset_path)
        print(f"Dataset type: {type(dataset)}")
        print(f"Number of trajectories: {len(dataset)}")
        
        if len(dataset) > 0:
            first_traj = dataset[0]
            print(f"First trajectory type: {type(first_traj)}")
            print(f"Boxes in first trajectory: {len(first_traj)}")
            print(f"First 5 boxes: {first_traj[:5]}")
            print(f"Last 5 boxes: {first_traj[-5:]}")
            
            # Check box dimension statistics
            all_boxes = [box for traj in dataset for box in traj]
            if all_boxes:
                widths = [box[0] for box in all_boxes]
                heights = [box[1] for box in all_boxes]
                depths = [box[2] for box in all_boxes]
                
                print(f"\nBox Statistics:")
                print(f"Width  - min: {min(widths)}, max: {max(widths)}, avg: {np.mean(widths):.2f}")
                print(f"Height - min: {min(heights)}, max: {max(heights)}, avg: {np.mean(heights):.2f}")
                print(f"Depth  - min: {min(depths)}, max: {max(depths)}, avg: {np.mean(depths):.2f}")
                
    except Exception as e:
        print(f"ERROR loading dataset: {e}")

def test_load_box_creator(dataset_path: str) -> None:
    """
    Test the LoadBoxCreator with a custom dataset.
    
    Args:
        dataset_path: Path to the dataset file
    """
    print(f"\n=== Testing LoadBoxCreator with: {dataset_path} ===")
    
    if not os.path.exists(dataset_path):
        print(f"ERROR: Dataset file not found at {dataset_path}")
        return
    
    try:
        # Create LoadBoxCreator instance
        box_creator = LoadBoxCreator(dataset_path)
        
        print(f"Successfully loaded dataset with {box_creator.traj_nums} trajectories")
        
        # Test reset and box generation
        box_creator.reset()
        
        print("Generated boxes from first trajectory:")
        for i in range(min(10, len(box_creator.box_set))):
            box_creator.generate_box_size()
            if box_creator.box_list:
                print(f"  Box {i+1}: {box_creator.box_list[-1]}")
        
        # Test multiple trajectory cycling
        print(f"\nTesting trajectory cycling...")
        original_index = box_creator.index
        for traj_idx in range(min(3, box_creator.traj_nums)):
            box_creator.reset()
            print(f"Trajectory {box_creator.index-1}: first box = {box_creator.box_set[0] if box_creator.box_set else 'None'}")
            
    except Exception as e:
        print(f"ERROR testing LoadBoxCreator: {e}")

def test_environment_with_custom_dataset(dataset_path: str) -> None:
    """
    Test the packing environment with a custom dataset.
    
    Args:
        dataset_path: Path to the dataset file
    """
    print(f"\n=== Testing Environment with Custom Dataset: {dataset_path} ===")
    
    if not os.path.exists(dataset_path):
        print(f"ERROR: Dataset file not found at {dataset_path}")
        return
    
    try:
        # Register environments
        registration_envs()
        
        # Create environment with custom dataset
        env = gym.make(
            'OnlinePack-v1',
            container_size=(10, 10, 10),
            data_name=dataset_path,
            load_test_data=True,  # This enables LoadBoxCreator
            enable_rotation=False,
            reward_type="terminal",
            action_scheme="heightmap",
            k_placement=100
        )
        
        print("Environment created successfully!")
        print(f"Observation space: {env.observation_space}")
        print(f"Action space: {env.action_space}")
        
        # Run a short episode
        obs, info = env.reset()
        print(f"Initial observation shape: {obs.shape}")
        print(f"Reset info: {info}")
        
        steps = 0
        max_steps = 10
        
        while steps < max_steps:
            # Take a random action
            action = env.action_space.sample()
            obs, reward, terminated, truncated, info = env.step(action)
            
            steps += 1
            print(f"Step {steps}: action={action}, reward={reward:.4f}, terminated={terminated}")
            print(f"  Info: {info}")
            
            if terminated or truncated:
                print("Episode finished!")
                break
                
        env.close()
        
    except Exception as e:
        print(f"ERROR testing environment: {e}")

def compare_datasets(dataset_paths: list) -> None:
    """
    Compare multiple datasets.
    
    Args:
        dataset_paths: List of paths to dataset files
    """
    print(f"\n=== Comparing Datasets ===")
    
    for path in dataset_paths:
        if os.path.exists(path):
            dataset = torch.load(path)
            all_boxes = [box for traj in dataset for box in traj]
            
            if all_boxes:
                volumes = [box[0] * box[1] * box[2] for box in all_boxes]
                avg_volume = np.mean(volumes)
                
                print(f"{os.path.basename(path)}:")
                print(f"  Trajectories: {len(dataset)}")
                print(f"  Total boxes: {len(all_boxes)}")
                print(f"  Avg volume: {avg_volume:.2f}")
        else:
            print(f"{path}: FILE NOT FOUND")

def main():
    """
    Main function demonstrating dataset loading and usage.
    """
    print("Custom Dataset Loading Examples")
    print("=" * 50)
    
    # Define dataset paths (these would be created by create_custom_dataset.py)
    dataset_paths = [
        "datasets/random_boxes.pt",
        "datasets/predefined_boxes.pt",
        "datasets/progressive_boxes.pt"
    ]
    
    # Check if datasets exist
    existing_datasets = [path for path in dataset_paths if os.path.exists(path)]
    
    if not existing_datasets:
        print("No custom datasets found!")
        print("Please run 'python create_custom_dataset.py' first to create sample datasets.")
        return
    
    # Inspect each dataset
    for dataset_path in existing_datasets:
        inspect_dataset(dataset_path)
    
    # Test LoadBoxCreator with first available dataset
    if existing_datasets:
        test_load_box_creator(existing_datasets[0])
    
    # Test environment integration with first available dataset
    if existing_datasets:
        test_environment_with_custom_dataset(existing_datasets[0])
    
    # Compare datasets if multiple exist
    if len(existing_datasets) > 1:
        compare_datasets(existing_datasets)

if __name__ == "__main__":
    main()


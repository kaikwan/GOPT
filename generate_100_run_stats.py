#!/usr/bin/env python3
"""
Script to run 100 test episodes and generate comprehensive statistics
in the format: Mean, Stdev, p25, p50, p75 for both GCUs and Objects transferred
"""

import os
import sys
import numpy as np
import torch
import gymnasium as gym
from tianshou.utils.net.common import ActorCritic

# Add current directory to path
curr_path = os.path.dirname(os.path.abspath(__file__))
sys.path.append(curr_path)

from ts_train import build_net
import arguments
from tools import *
from mycollector import PackCollector
from masked_ppo import MaskedPPOPolicy

def calculate_percentiles(data):
    """Calculate percentiles for statistical analysis"""
    return {
        'mean': np.mean(data),
        'stdev': np.std(data),
        'p25': np.percentile(data, 25),
        'p50': np.percentile(data, 50),  # median
        'p75': np.percentile(data, 75)
    }

def run_100_episodes(args):
    """Run 100 test episodes and collect statistics"""
    
    # Set up device
    if args.cuda and torch.cuda.is_available():
        device = torch.device("cuda", args.device)
    else:
        device = torch.device("cpu")
        
    set_seed(args.seed, args.cuda, args.cuda_deterministic)

    # Create environment
    test_env = gym.make(
        args.env.id, 
        container_size=args.env.container_size,
        enable_rotation=args.env.rot,
        data_type=args.env.box_type,
        item_set=args.env.box_size_set, 
        reward_type=args.train.reward_type,
        action_scheme=args.env.scheme,
        k_placement=args.env.k_placement,
        is_render=False  # No rendering for statistical runs
    )

    # Build and load model
    actor, critic = build_net(args, device)
    actor_critic = ActorCritic(actor, critic)
    optim = torch.optim.Adam(actor_critic.parameters(), lr=args.opt.lr, eps=args.opt.eps)
    
    # Create policy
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
    
    # Load trained model
    try:
        policy.load_state_dict(torch.load(args.ckp, map_location=device))
        print(f"✓ Model loaded from: {args.ckp}")
    except FileNotFoundError:
        print(f"✗ ERROR: Model file not found at {args.ckp}")
        print("Please provide a valid checkpoint path via --ckp argument")
        return None, None

    # Create collector
    test_collector = PackCollector(policy, test_env)

    print(f"🚀 Running 100 test episodes...")
    print(f"Container size: {args.env.container_size}")
    print(f"Box type: {args.env.box_type}")
    print(f"Action scheme: {args.env.scheme}")
    print("-" * 60)

    # Run 100 episodes
    result = test_collector.collect(n_episode=100, render=False)
    
    # Extract GCUs (space utilization ratios) and Objects transferred (number of boxes placed)
    gcus = result['ratios']  # Space utilization ratios
    objects_transferred = result['nums']  # Number of boxes successfully placed
    
    print(f"✓ Completed {result['n/ep']} episodes")
    print()
    
    return gcus, objects_transferred

def print_formatted_results(gcus, objects_transferred):
    """Print results in the requested format"""
    
    if gcus is None or objects_transferred is None:
        print("❌ Failed to collect data")
        return
    
    # Calculate statistics
    gcu_stats = calculate_percentiles(gcus)
    obj_stats = calculate_percentiles(objects_transferred)
    
    # Print header
    print("=" * 80)
    print("100 RUNS STATISTICAL ANALYSIS")
    print("=" * 80)
    print()
    
    # Print in requested format
    print("100 runs\tGCUs\t\t\t\t\tObjects transferred")
    print("\tMean\tStdev\tp25\tp50\tp75\tMean\tStdev\tp25\tp50\tp75")
    print("-" * 80)
    
    # Format numbers to 4 decimal places
    print(f"\t{gcu_stats['mean']:.4f}\t{gcu_stats['stdev']:.4f}\t"
          f"{gcu_stats['p25']:.4f}\t{gcu_stats['p50']:.4f}\t{gcu_stats['p75']:.4f}\t"
          f"{obj_stats['mean']:.4f}\t{obj_stats['stdev']:.4f}\t"
          f"{obj_stats['p25']:.4f}\t{obj_stats['p50']:.4f}\t{obj_stats['p75']:.4f}")
    
    print()
    print("=" * 80)
    
    # Additional detailed statistics
    print("DETAILED STATISTICS:")
    print("-" * 40)
    print("GCUs (Space Utilization Ratios):")
    print(f"  Mean: {gcu_stats['mean']:.6f}")
    print(f"  Standard Deviation: {gcu_stats['stdev']:.6f}")
    print(f"  25th Percentile: {gcu_stats['p25']:.6f}")
    print(f"  50th Percentile (Median): {gcu_stats['p50']:.6f}")
    print(f"  75th Percentile: {gcu_stats['p75']:.6f}")
    print(f"  Min: {np.min(gcus):.6f}")
    print(f"  Max: {np.max(gcus):.6f}")
    print()
    
    print("Objects Transferred (Boxes Placed):")
    print(f"  Mean: {obj_stats['mean']:.2f}")
    print(f"  Standard Deviation: {obj_stats['stdev']:.2f}")
    print(f"  25th Percentile: {obj_stats['p25']:.1f}")
    print(f"  50th Percentile (Median): {obj_stats['p50']:.1f}")
    print(f"  75th Percentile: {obj_stats['p75']:.1f}")
    print(f"  Min: {int(np.min(objects_transferred))}")
    print(f"  Max: {int(np.max(objects_transferred))}")
    print()
    
    # Success rate analysis
    print("SUCCESS ANALYSIS:")
    print("-" * 40)
    high_util = np.sum(gcus > 0.5)  # Episodes with >50% utilization
    very_high_util = np.sum(gcus > 0.7)  # Episodes with >70% utilization
    
    print(f"Episodes with >50% space utilization: {high_util}/100 ({high_util}%)")
    print(f"Episodes with >70% space utilization: {very_high_util}/100 ({very_high_util}%)")
    print(f"Average boxes placed per episode: {obj_stats['mean']:.1f}")
    
    # Performance consistency
    cv_gcu = gcu_stats['stdev'] / gcu_stats['mean'] if gcu_stats['mean'] > 0 else 0
    cv_obj = obj_stats['stdev'] / obj_stats['mean'] if obj_stats['mean'] > 0 else 0
    print(f"Coefficient of Variation (GCUs): {cv_gcu:.4f}")
    print(f"Coefficient of Variation (Objects): {cv_obj:.4f}")

def save_detailed_results(gcus, objects_transferred, filename="100_runs_detailed.txt"):
    """Save detailed episode-by-episode results to file"""
    
    if gcus is None or objects_transferred is None:
        return
        
    with open(filename, 'w') as f:
        f.write("Episode-by-Episode Results (100 Runs)\n")
        f.write("=" * 50 + "\n")
        f.write("Episode\tGCU (Ratio)\tObjects Transferred\n")
        f.write("-" * 50 + "\n")
        
        for i, (gcu, obj) in enumerate(zip(gcus, objects_transferred), 1):
            f.write(f"{i:3d}\t{gcu:.6f}\t{obj:3d}\n")
        
        f.write("\n")
        gcu_stats = calculate_percentiles(gcus)
        obj_stats = calculate_percentiles(objects_transferred)
        
        f.write("Summary Statistics:\n")
        f.write("-" * 20 + "\n")
        f.write(f"GCUs - Mean: {gcu_stats['mean']:.6f}, Std: {gcu_stats['stdev']:.6f}\n")
        f.write(f"Objects - Mean: {obj_stats['mean']:.2f}, Std: {obj_stats['stdev']:.2f}\n")
    
    print(f"📁 Detailed results saved to: {filename}")

def main():
    """Main function"""
    registration_envs()
    args = arguments.get_args()
    args.train.algo = args.train.algo.upper()
    
    # Force 100 episodes and no rendering
    args.test_episode = 100
    args.render = False
    
    # Set seed for reproducibility
    args.seed = 5
    
    print("🎯 GOPT 100-Episode Statistical Analysis")
    print(f"📊 Running analysis with container size: {args.env.container_size}")
    
    # Check if checkpoint exists
    if not hasattr(args, 'ckp') or not args.ckp:
        print("❌ ERROR: No checkpoint file specified!")
        print("Please provide a checkpoint file using: --ckp path/to/your/model.pth")
        return
    
    if not os.path.exists(args.ckp):
        print(f"❌ ERROR: Checkpoint file not found: {args.ckp}")
        print("Please provide a valid checkpoint file path")
        return
    
    # Run the analysis
    gcus, objects_transferred = run_100_episodes(args)
    
    if gcus is not None and objects_transferred is not None:
        # Print formatted results
        print_formatted_results(gcus, objects_transferred)
        
        # Save detailed results
        save_detailed_results(gcus, objects_transferred)
        
        print("\n🎉 Analysis complete!")
    else:
        print("❌ Analysis failed!")

if __name__ == '__main__':
    main()


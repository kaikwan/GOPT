#!/usr/bin/env python3
"""
Simple script to run 100 episodes and output statistics in the requested format.
This modifies the existing ts_test.py approach to provide the exact output format requested.
"""

import os
import sys
import numpy as np

# Add current directory to path
curr_path = os.path.dirname(os.path.abspath(__file__))
sys.path.append(curr_path)

# Import the existing test function and modify it
from ts_test import test
import arguments
from tools import registration_envs

def calculate_stats(data):
    """Calculate mean, stdev, p25, p50, p75 for a dataset"""
    return {
        'mean': np.mean(data),
        'stdev': np.std(data),
        'p25': np.percentile(data, 25),
        'p50': np.percentile(data, 50),  # median
        'p75': np.percentile(data, 75)
    }

def run_modified_test(args):
    """Modified version of the test function that returns statistics"""
    
    import torch
    import gymnasium as gym
    from tianshou.utils.net.common import ActorCritic
    from ts_train import build_net
    from tools import set_seed, CategoricalMasked
    from mycollector import PackCollector
    from masked_ppo import MaskedPPOPolicy

    if args.cuda and torch.cuda.is_available():
        device = torch.device("cuda", args.device)
    else:
        device = torch.device("cpu")
        
    set_seed(args.seed, args.cuda, args.cuda_deterministic)

    # environment
    test_env = gym.make(
        args.env.id, 
        container_size=args.env.container_size,
        enable_rotation=args.env.rot,
        data_type=args.env.box_type,
        item_set=args.env.box_size_set, 
        reward_type=args.train.reward_type,
        action_scheme=args.env.scheme,
        k_placement=args.env.k_placement,
        is_render=False  # Disable rendering for batch runs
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
        print(f"✓ Loaded model from: {args.ckp}")
    except FileNotFoundError:
        print(f"✗ ERROR: Model file not found: {args.ckp}")
        print("Please specify a valid model checkpoint with --ckp")
        return None

    test_collector = PackCollector(policy, test_env)

    # Run 100 episodes
    print("Running 100 test episodes...")
    result = test_collector.collect(n_episode=100, render=False)
    
    return result

def print_results_table(gcus, objects):
    """Print results in the exact format requested"""
    
    gcu_stats = calculate_stats(gcus)
    obj_stats = calculate_stats(objects)
    
    print("\n" + "="*90)
    print("100 RUNS RESULTS")
    print("="*90)
    print("100 runs\tGCUs\t\t\t\t\tObjects transferred")
    print("\tMean\tStdev\tp25\tp50\tp75\tMean\tStdev\tp25\tp50\tp75")
    print("-"*90)
    
    # Print the main results row
    print(f"\t{gcu_stats['mean']:.4f}\t{gcu_stats['stdev']:.4f}\t"
          f"{gcu_stats['p25']:.4f}\t{gcu_stats['p50']:.4f}\t{gcu_stats['p75']:.4f}\t"
          f"{obj_stats['mean']:.4f}\t{obj_stats['stdev']:.4f}\t"
          f"{obj_stats['p25']:.4f}\t{obj_stats['p50']:.4f}\t{obj_stats['p75']:.4f}")
    
    print("="*90)

def main():
    """Main function"""
    
    # Register environments
    registration_envs()
    
    # Get arguments
    args = arguments.get_args()
    args.train.algo = args.train.algo.upper()
    
    # Override settings for 100-run analysis
    args.test_episode = 100
    args.render = False
    args.seed = 5
    
    print(f"🎯 GOPT 100-Episode Analysis")
    print(f"Container size: {args.env.container_size}")
    print(f"Box type: {args.env.box_type}")
    print(f"Action scheme: {args.env.scheme}")
    
    # Check if model checkpoint is provided
    if not hasattr(args, 'ckp') or not args.ckp:
        print("\n❌ ERROR: No model checkpoint specified!")
        print("Usage: python run_100_stats.py --ckp path/to/your/model.pth")
        print("\nExample:")
        print("python run_100_stats.py --ckp logs/experiment/your_experiment/policy_step_best.pth")
        return
    
    if not os.path.exists(args.ckp):
        print(f"\n❌ ERROR: Model file not found: {args.ckp}")
        return
    
    # Run the test
    result = run_modified_test(args)
    
    if result is None:
        print("❌ Test failed!")
        return
    
    # Extract the metrics
    gcus = result['ratios']  # GCUs = Space utilization ratios
    objects_transferred = result['nums']  # Number of boxes successfully placed
    
    # Print individual episode results (optional, comment out if you only want the summary)
    print("\nEpisode-by-episode results:")
    print("Episode\tGCU\tObjects")
    print("-" * 25)
    for i in range(min(10, len(gcus))):  # Show first 10 episodes
        print(f"{i+1:3d}\t{gcus[i]:.4f}\t{int(objects_transferred[i]):3d}")
    if len(gcus) > 10:
        print("...")
        print(f"(showing first 10 of {len(gcus)} episodes)")
    
    # Print the summary table in requested format
    print_results_table(gcus, objects_transferred)
    
    # Additional summary
    print(f"\nSummary:")
    print(f"• Average space utilization: {np.mean(gcus):.4f} ({np.mean(gcus)*100:.2f}%)")
    print(f"• Average boxes placed: {np.mean(objects_transferred):.1f}")
    print(f"• Best episode: {np.max(gcus):.4f} utilization with {int(np.max(objects_transferred))} boxes")
    print(f"• Episodes with >50% utilization: {np.sum(gcus > 0.5)}/100")

if __name__ == '__main__':
    main()


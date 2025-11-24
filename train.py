"""
Training script for the Connect4 RL Agent
Trains the agent through self-play using Monte Carlo Tree Search
"""

import argparse
from agent import RLAgent


def main():
    parser = argparse.ArgumentParser(description='Train Connect4 RL Agent')
    parser.add_argument('--games', type=int, default=100, help='Number of training games (default: 100)')
    parser.add_argument('--iterations', type=int, default=2000, help='MCTS iterations per move (default: 2000, higher = stronger but slower)')
    parser.add_argument('--exploration', type=float, default=1.414, help='MCTS exploration constant (default: 1.414)')
    parser.add_argument('--load', type=str, default=None, help='Path to load existing agent')
    parser.add_argument('--save', type=str, default='trained_agent.pkl', help='Path to save trained agent')
    parser.add_argument('--save-interval', type=int, default=10, help='Save checkpoint every N games (0 to disable)')
    parser.add_argument('--checkpoint-dir', type=str, default='checkpoints', help='Directory for checkpoints (default: checkpoints)')
    
    args = parser.parse_args()
    
    # Create or load agent
    agent = RLAgent(mcts_iterations=args.iterations, exploration_constant=args.exploration)
    
    if args.load:
        agent.load(args.load)
        print(f"Loaded agent from {args.load}")
    
    # Train agent
    print(f"Training agent with {args.iterations} MCTS iterations per move")
    print(f"Exploration constant: {args.exploration}")
    print(f"Checkpoints will be saved to: {args.checkpoint_dir}/")
    print()
    stats = agent.train_self_play(num_games=args.games, save_interval=args.save_interval, checkpoint_dir=args.checkpoint_dir)
    
    # Save final agent
    agent.save(args.save)
    print(f"\nTraining complete! Agent saved to {args.save}")
    print(f"Final statistics:")
    print(f"  Wins: {stats['wins']}")
    print(f"  Losses: {stats['losses']}")
    print(f"  Ties: {stats['ties']}")
    print(f"  Win Rate: {stats['win_rate'] * 100:.2f}%")
    print(f"\nTo use this agent, run: python ui.py or python play_cli.py --agent {args.save}")


if __name__ == '__main__':
    main()


"""
Reinforcement Learning Agent using Monte Carlo Tree Search
The agent learns to play Connect4 by self-play and MCTS.
"""

import numpy as np
import pickle
import os
from typing import List, Tuple, Optional
from connect4_game import Connect4Game, Player
from mcts import MCTS


class RLAgent:
    """
    Reinforcement Learning Agent that uses MCTS for decision making.
    The agent can be trained through self-play and learns from game outcomes.
    """
    
    def __init__(self, mcts_iterations: int = 2000, exploration_constant: float = 1.414):
        self.mcts = MCTS(iterations=mcts_iterations, exploration_constant=exploration_constant)
        self.mcts_iterations = mcts_iterations
        self.exploration_constant = exploration_constant
        self.training_history = []
        
    def get_move(self, game_state: Connect4Game, use_temperature: bool = False, temperature: float = 1.0) -> int:
        """
        Get the best move for the current game state using MCTS.
        
        Args:
            game_state: Current Connect4 game state
            use_temperature: If True, use temperature for exploration during training
            temperature: Temperature parameter for move selection (higher = more random)
        
        Returns:
            Column index (0-6) of the best move
        """
        if use_temperature and temperature > 0:
            # Get move probabilities and sample based on temperature
            probs = self.mcts.get_move_probabilities(game_state)
            # Apply temperature
            probs = np.power(probs, 1.0 / temperature)
            probs = probs / np.sum(probs)
            # Sample from distribution
            move = np.random.choice(7, p=probs)
            # Make sure it's a valid move
            valid_moves = game_state.get_valid_moves()
            if move not in valid_moves:
                move = np.random.choice(valid_moves)
            return move
        else:
            # Use deterministic best move
            return self.mcts.search(game_state)
    
    def train_self_play(self, num_games: int = 100, save_interval: int = 10, checkpoint_dir: str = "checkpoints"):
        """
        Train the agent through self-play.
        Note: The current implementation uses MCTS but doesn't learn from past games.
        To improve performance, increase MCTS iterations rather than training more games.
        
        Args:
            num_games: Number of self-play games to play
            save_interval: Save agent state every N games (0 to disable checkpoints)
            checkpoint_dir: Directory to save checkpoints (default: "checkpoints")
        """
        wins = 0
        losses = 0
        ties = 0
        
        # Create checkpoint directory if saving checkpoints
        if save_interval > 0:
            os.makedirs(checkpoint_dir, exist_ok=True)
        
        print(f"Starting self-play training for {num_games} games...")
        print(f"Note: This agent uses MCTS but doesn't learn from past games.")
        print(f"To improve performance, increase MCTS iterations (--iterations) rather than training more games.")
        print()
        
        for game_num in range(num_games):
            game = Connect4Game()
            moves = []
            
            # Play game
            while not game.game_over:
                # Get move from MCTS
                move = self.get_move(game, use_temperature=True, temperature=1.0)
                game.make_move(move)
                moves.append((game.get_state().copy(), move))
                
                if game.game_over:
                    break
                
                # Opponent's move (also using MCTS, but with different perspective)
                opponent_move = self.get_move(game, use_temperature=True, temperature=1.0)
                game.make_move(opponent_move)
                moves.append((game.get_state().copy(), opponent_move))
            
            # Record outcome
            result = game.get_result(Player.PLAYER1)
            if result == 1.0:
                wins += 1
            elif result == 0.0:
                losses += 1
            else:
                ties += 1
            
            # Store training data
            self.training_history.append({
                'game_num': game_num,
                'moves': len(moves),
                'result': result,
                'winner': game.winner
            })
            
            if (game_num + 1) % 10 == 0:
                print(f"Game {game_num + 1}/{num_games} - Wins: {wins}, Losses: {losses}, Ties: {ties}")
            
            # Save periodically
            if save_interval > 0 and (game_num + 1) % save_interval == 0:
                checkpoint_path = os.path.join(checkpoint_dir, f"agent_checkpoint_{game_num + 1}.pkl")
                self.save(checkpoint_path)
        
        print(f"\nTraining complete!")
        print(f"Final stats - Wins: {wins}, Losses: {losses}, Ties: {ties}")
        print(f"Win rate: {wins / num_games * 100:.2f}%")
        print(f"\nNote: In self-play, ~50/50 win rate is expected since both sides use the same algorithm.")
        print(f"To improve AI strength, increase MCTS iterations (e.g., --iterations 2000 or 5000)")
        
        return {
            'wins': wins,
            'losses': losses,
            'ties': ties,
            'win_rate': wins / num_games
        }
    
    def save(self, filepath: str):
        """Save the agent's state to a file"""
        agent_data = {
            'mcts_iterations': self.mcts_iterations,
            'exploration_constant': self.exploration_constant,
            'training_history': self.training_history
        }
        with open(filepath, 'wb') as f:
            pickle.dump(agent_data, f)
        print(f"Agent saved to {filepath}")
    
    def load(self, filepath: str):
        """Load the agent's state from a file"""
        if not os.path.exists(filepath):
            print(f"File {filepath} not found. Starting with fresh agent.")
            return
        
        with open(filepath, 'rb') as f:
            agent_data = pickle.load(f)
        
        self.mcts_iterations = agent_data.get('mcts_iterations', 1000)
        self.exploration_constant = agent_data.get('exploration_constant', 1.414)
        self.training_history = agent_data.get('training_history', [])
        self.mcts = MCTS(iterations=self.mcts_iterations, exploration_constant=self.exploration_constant)
        print(f"Agent loaded from {filepath}")
    
    def play_game(self, opponent_move_func, verbose: bool = True) -> Optional[Player]:
        """
        Play a game against an opponent.
        
        Args:
            opponent_move_func: Function that takes a game state and returns a move
            verbose: If True, print the board after each move
        
        Returns:
            The winner (Player.PLAYER1, Player.PLAYER2, or None for tie)
        """
        game = Connect4Game()
        
        if verbose:
            print("Starting game! You are Player 2 (O), AI is Player 1 (X)")
            game.print_board()
        
        while not game.game_over:
            # Agent's move (Player 1)
            if verbose:
                print("AI is thinking...")
            agent_move = self.get_move(game, use_temperature=False)
            game.make_move(agent_move)
            
            if verbose:
                print(f"AI plays column {agent_move + 1}")
                game.print_board()
            
            if game.game_over:
                break
            
            # Opponent's move (Player 2)
            opponent_move = opponent_move_func(game)
            if opponent_move is None:
                print("Game cancelled.")
                return None
            
            if not game.make_move(opponent_move):
                print("Invalid move! Try again.")
                continue
            
            if verbose:
                print(f"You play column {opponent_move + 1}")
                game.print_board()
        
        # Game over
        if verbose:
            if game.winner == Player.PLAYER1:
                print("AI wins!")
            elif game.winner == Player.PLAYER2:
                print("You win!")
            else:
                print("It's a tie!")
        
        return game.winner


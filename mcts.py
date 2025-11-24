"""
Monte Carlo Tree Search (MCTS) Implementation
Used for decision making in the Connect4 game.
"""

import numpy as np
import math
from typing import Optional, List
from connect4_game import Connect4Game, Player
import random


class MCTSNode:
    """Node in the Monte Carlo Tree"""
    
    def __init__(self, game_state: Connect4Game, parent: Optional['MCTSNode'] = None, move: Optional[int] = None):
        self.game_state = game_state
        self.parent = parent
        self.move = move  # The move that led to this node
        self.children: List['MCTSNode'] = []
        self.visits = 0
        self.wins = 0.0
        self.untried_moves = game_state.get_valid_moves()
        
    def is_fully_expanded(self) -> bool:
        """Check if all possible moves have been tried"""
        return len(self.untried_moves) == 0
    
    def is_terminal(self) -> bool:
        """Check if this is a terminal node (game over)"""
        return self.game_state.game_over
    
    def select_child(self, exploration_constant: float = 1.414) -> 'MCTSNode':
        """
        Select a child node using UCB1 formula
        UCB1 = (wins / visits) + c * sqrt(ln(parent_visits) / visits)
        """
        best_score = float('-inf')
        best_children = []
        
        for child in self.children:
            if child.visits == 0:
                ucb_score = float('inf')
            else:
                exploitation = child.wins / child.visits
                exploration = exploration_constant * math.sqrt(
                    math.log(self.visits) / child.visits
                )
                ucb_score = exploitation + exploration
            
            if ucb_score > best_score:
                best_score = ucb_score
                best_children = [child]
            elif ucb_score == best_score:
                best_children.append(child)
        
        return random.choice(best_children)
    
    def expand(self) -> 'MCTSNode':
        """Expand the tree by adding a new child node"""
        move = self.untried_moves.pop()
        new_game_state = self.game_state.copy()
        new_game_state.make_move(move)
        child = MCTSNode(new_game_state, parent=self, move=move)
        self.children.append(child)
        return child
    
    def simulate(self) -> float:
        """
        Simulate a random game from this node until termination.
        Returns the result from the perspective of the node's current player.
        """
        sim_game = self.game_state.copy()
        player_at_node = sim_game.current_player
        
        while not sim_game.game_over:
            valid_moves = sim_game.get_valid_moves()
            if not valid_moves:
                break
            move = random.choice(valid_moves)
            sim_game.make_move(move)
        
        result = sim_game.get_result(player_at_node)
        return result
    
    def backpropagate(self, result: float):
        """
        Backpropagate the simulation result up the tree.
        result: 1.0 for win from current player's perspective, 0.0 for loss, 0.5 for tie
        """
        self.visits += 1
        self.wins += result
        
        if self.parent is not None:
            # From parent's perspective, result is inverted (opponent's perspective)
            self.parent.backpropagate(1.0 - result)


class MCTS:
    """Monte Carlo Tree Search algorithm"""
    
    def __init__(self, iterations: int = 1000, exploration_constant: float = 1.414):
        self.iterations = iterations
        self.exploration_constant = exploration_constant
    
    def search(self, game_state: Connect4Game) -> int:
        """
        Perform MCTS search and return the best move.
        Returns the column index (0-6) of the best move.
        """
        root = MCTSNode(game_state)
        
        for _ in range(self.iterations):
            # Selection: traverse from root to leaf
            node = root
            while not node.is_terminal() and node.is_fully_expanded():
                node = node.select_child(self.exploration_constant)
            
            # Expansion: add a new child if possible
            if not node.is_terminal() and not node.is_fully_expanded():
                node = node.expand()
            
            # Simulation: play random game to termination
            result = node.simulate()
            
            # Backpropagation: update statistics
            node.backpropagate(result)
        
        # Select the best move based on visit counts
        if not root.children:
            # Fallback: return a random valid move
            valid_moves = game_state.get_valid_moves()
            return random.choice(valid_moves) if valid_moves else 0
        
        best_child = max(root.children, key=lambda c: c.visits)
        return best_child.move
    
    def get_move_probabilities(self, game_state: Connect4Game) -> np.ndarray:
        """
        Get move probabilities based on visit counts.
        Returns a probability distribution over all 7 columns.
        """
        root = MCTSNode(game_state)
        
        for _ in range(self.iterations):
            node = root
            while not node.is_terminal() and node.is_fully_expanded():
                node = node.select_child(self.exploration_constant)
            
            if not node.is_terminal() and not node.is_fully_expanded():
                node = node.expand()
            
            result = node.simulate()
            node.backpropagate(result)
        
        # Create probability distribution
        probs = np.zeros(7)
        total_visits = sum(child.visits for child in root.children)
        
        if total_visits > 0:
            for child in root.children:
                probs[child.move] = child.visits / total_visits
        else:
            # Uniform distribution over valid moves
            valid_moves = game_state.get_valid_moves()
            if valid_moves:
                prob = 1.0 / len(valid_moves)
                for move in valid_moves:
                    probs[move] = prob
        
        return probs


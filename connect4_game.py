"""
Connect4 Game Implementation
Implements the game board, rules, and game state management.
"""

import numpy as np
from typing import Optional, List, Tuple
from enum import Enum


class Player(Enum):
    """Represents the two players in the game"""
    EMPTY = 0
    PLAYER1 = 1  # AI/Agent
    PLAYER2 = 2  # Human/Opponent


class Connect4Game:
    """Connect4 game implementation with 7 columns and 6 rows"""
    
    def __init__(self):
        self.rows = 6
        self.cols = 7
        self.board = np.zeros((self.rows, self.cols), dtype=int)
        self.current_player = Player.PLAYER1
        self.game_over = False
        self.winner = None
        self.move_history = []
        
    def copy(self):
        """Create a deep copy of the game state"""
        new_game = Connect4Game()
        new_game.board = self.board.copy()
        new_game.current_player = self.current_player
        new_game.game_over = self.game_over
        new_game.winner = self.winner
        new_game.move_history = self.move_history.copy()
        return new_game
    
    def get_valid_moves(self) -> List[int]:
        """Get list of valid column indices (0-6) where a coin can be dropped"""
        valid_moves = []
        for col in range(self.cols):
            if self.board[0, col] == Player.EMPTY.value:
                valid_moves.append(col)
        return valid_moves
    
    def make_move(self, col: int) -> bool:
        """
        Make a move by dropping a coin in the specified column.
        Returns True if move was successful, False otherwise.
        """
        if col < 0 or col >= self.cols:
            return False
        
        if self.game_over:
            return False
        
        # Find the lowest empty row in the column
        for row in range(self.rows - 1, -1, -1):
            if self.board[row, col] == Player.EMPTY.value:
                self.board[row, col] = self.current_player.value
                self.move_history.append((row, col))
                
                # Check if game is over
                if self._check_win(row, col):
                    self.game_over = True
                    self.winner = self.current_player
                elif len(self.move_history) == self.rows * self.cols:
                    # Board is full - tie
                    self.game_over = True
                    self.winner = None
                else:
                    # Switch player
                    self.current_player = Player.PLAYER2 if self.current_player == Player.PLAYER1 else Player.PLAYER1
                
                return True
        
        return False
    
    def _check_win(self, row: int, col: int) -> bool:
        """Check if the last move resulted in a win"""
        player_value = self.board[row, col]
        
        # Check horizontal
        count = 1
        # Check left
        for c in range(col - 1, -1, -1):
            if self.board[row, c] == player_value:
                count += 1
            else:
                break
        # Check right
        for c in range(col + 1, self.cols):
            if self.board[row, c] == player_value:
                count += 1
            else:
                break
        if count >= 4:
            return True
        
        # Check vertical
        count = 1
        # Check down
        for r in range(row + 1, self.rows):
            if self.board[r, col] == player_value:
                count += 1
            else:
                break
        # Check up (shouldn't be needed, but for completeness)
        for r in range(row - 1, -1, -1):
            if self.board[r, col] == player_value:
                count += 1
            else:
                break
        if count >= 4:
            return True
        
        # Check diagonal (top-left to bottom-right)
        count = 1
        # Check top-left
        r, c = row - 1, col - 1
        while r >= 0 and c >= 0 and self.board[r, c] == player_value:
            count += 1
            r -= 1
            c -= 1
        # Check bottom-right
        r, c = row + 1, col + 1
        while r < self.rows and c < self.cols and self.board[r, c] == player_value:
            count += 1
            r += 1
            c += 1
        if count >= 4:
            return True
        
        # Check diagonal (top-right to bottom-left)
        count = 1
        # Check top-right
        r, c = row - 1, col + 1
        while r >= 0 and c < self.cols and self.board[r, c] == player_value:
            count += 1
            r -= 1
            c += 1
        # Check bottom-left
        r, c = row + 1, col - 1
        while r < self.rows and c >= 0 and self.board[r, c] == player_value:
            count += 1
            r += 1
            c -= 1
        if count >= 4:
            return True
        
        return False
    
    def get_state(self) -> np.ndarray:
        """Get the current board state as a numpy array"""
        return self.board.copy()
    
    def print_board(self):
        """Print the board in a human-readable format"""
        print("\n  " + " ".join([str(i) for i in range(1, self.cols + 1)]))
        for row in range(self.rows):
            print(f"{row + 1} ", end="")
            for col in range(self.cols):
                cell = self.board[row, col]
                if cell == Player.PLAYER1.value:
                    print("X", end=" ")
                elif cell == Player.PLAYER2.value:
                    print("O", end=" ")
                else:
                    print(".", end=" ")
            print()
        print()
    
    def get_result(self, player: Player) -> Optional[float]:
        """
        Get the game result from a player's perspective.
        Returns 1.0 for win, 0.0 for loss, 0.5 for tie, None if game not over.
        """
        if not self.game_over:
            return None
        
        if self.winner is None:
            return 0.5  # Tie
        elif self.winner == player:
            return 1.0  # Win
        else:
            return 0.0  # Loss


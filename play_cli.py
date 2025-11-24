"""
Command-line interface for playing Connect4 against the trained agent
"""

import argparse
from connect4_game import Connect4Game, Player
from agent import RLAgent


def get_human_move(game: Connect4Game) -> int:
    """Get move from human player via command line"""
    while True:
        try:
            col = input(f"Enter column (1-7) or 'q' to quit: ").strip()
            if col.lower() == 'q':
                return None
            col = int(col) - 1  # Convert to 0-indexed
            if col < 0 or col >= 7:
                print("Invalid column! Please enter a number between 1 and 7.")
                continue
            if col not in game.get_valid_moves():
                print("That column is full! Choose another column.")
                continue
            return col
        except ValueError:
            print("Invalid input! Please enter a number between 1 and 7.")


def main():
    parser = argparse.ArgumentParser(description='Play Connect4 against AI')
    parser.add_argument('--agent', type=str, default='trained_agent.pkl', 
                       help='Path to trained agent (default: trained_agent.pkl)')
    parser.add_argument('--iterations', type=int, default=1000,
                       help='MCTS iterations per move (default: 1000)')
    parser.add_argument('--human-first', action='store_true',
                       help='Let human player go first')
    
    args = parser.parse_args()
    
    # Initialize agent
    agent = RLAgent(mcts_iterations=args.iterations)
    agent.load(args.agent)
    
    print("=" * 50)
    print("Connect4 - Play against AI")
    print("=" * 50)
    print(f"Loaded agent: {args.agent}")
    print(f"MCTS iterations: {args.iterations}")
    print("\nYou are Player 2 (O), AI is Player 1 (X)")
    print("=" * 50)
    
    # Create game
    game = Connect4Game()
    
    if not args.human_first:
        # AI goes first
        print("\nAI goes first...")
        game.print_board()
        ai_move = agent.get_move(game, use_temperature=False)
        game.make_move(ai_move)
        print(f"AI plays column {ai_move + 1}")
        game.print_board()
    
    # Game loop
    while not game.game_over:
        # Human move
        human_move = get_human_move(game)
        if human_move is None:
            print("Game cancelled.")
            return
        
        game.make_move(human_move)
        print(f"You play column {human_move + 1}")
        game.print_board()
        
        if game.game_over:
            break
        
        # AI move
        print("AI is thinking...")
        ai_move = agent.get_move(game, use_temperature=False)
        game.make_move(ai_move)
        print(f"AI plays column {ai_move + 1}")
        game.print_board()
    
    # Game over
    print("\n" + "=" * 50)
    if game.winner == Player.PLAYER1:
        print("AI wins! 🤖")
    elif game.winner == Player.PLAYER2:
        print("You win! 🎉")
    else:
        print("It's a tie! 🤝")
    print("=" * 50)


if __name__ == '__main__':
    main()


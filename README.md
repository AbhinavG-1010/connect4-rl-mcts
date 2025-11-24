# Connect4 Reinforcement Learning with Monte Carlo Tree Search

A Connect4 game implementation featuring an AI agent trained using Reinforcement Learning and Monte Carlo Tree Search (MCTS). The agent learns to play through self-play and can compete against human players via a web-based UI.

## Features

- **Complete Connect4 Game Logic**: 7x6 board with win detection (horizontal, vertical, diagonal)
- **Monte Carlo Tree Search (MCTS)**: Advanced search algorithm for decision making
- **Reinforcement Learning Agent**: Self-learning agent that improves through self-play
- **Web-based UI**: Beautiful, interactive interface to play against the trained agent
- **Training Script**: Easy-to-use script for training the agent

## Installation

1. Clone or download this repository

2. Install required dependencies:
```bash
pip install -r requirements.txt
```

## Usage

### Training the Agent

Train the agent through self-play:

```bash
python train.py --games 100 --iterations 1000
```

**Arguments:**
- `--games`: Number of training games (default: 100)
- `--iterations`: MCTS iterations per move (default: 2000, higher = stronger but slower)
- `--exploration`: MCTS exploration constant (default: 1.414)
- `--load`: Path to load existing agent (optional)
- `--save`: Path to save trained agent (default: trained_agent.pkl)
- `--save-interval`: Save checkpoint every N games (default: 10, use 0 to disable)
- `--checkpoint-dir`: Directory for checkpoints (default: checkpoints)

**Example:**
```bash
# Train for 500 games with 2000 MCTS iterations
python train.py --games 500 --iterations 2000 --save my_agent.pkl

# Continue training from existing agent
python train.py --games 200 --load my_agent.pkl --save my_agent_v2.pkl
```

### Playing Against the Agent

Start the web UI:

```bash
python ui.py
```

Then open your browser and navigate to:
```
http://localhost:5000
```

**Note:** If you have a trained agent saved as `trained_agent.pkl`, the UI will automatically load it. Otherwise, it will use a default MCTS agent.

### Command Line Play (Alternative)

You can also play via command line by importing and using the agent:

```python
from connect4_game import Connect4Game
from agent import RLAgent

# Load agent
agent = RLAgent()
agent.load('trained_agent.pkl')

# Create game
game = Connect4Game()

# Play
while not game.game_over:
    game.print_board()
    
    # Your move
    col = int(input("Enter column (1-7): ")) - 1
    game.make_move(col)
    
    if game.game_over:
        break
    
    # AI move
    ai_move = agent.get_move(game)
    print(f"AI plays column {ai_move + 1}")
    game.make_move(ai_move)

game.print_board()
if game.winner:
    print(f"Winner: {game.winner}")
else:
    print("It's a tie!")
```

## How It Works

### Monte Carlo Tree Search (MCTS)

MCTS is a heuristic search algorithm that builds a search tree by:
1. **Selection**: Traverse from root to leaf using UCB1 formula
2. **Expansion**: Add new child nodes for unexplored moves
3. **Simulation**: Play random games to termination
4. **Backpropagation**: Update statistics based on outcomes

The algorithm balances exploration (trying new moves) and exploitation (using known good moves).

### Reinforcement Learning

The agent learns through self-play:
- Plays games against itself
- Uses MCTS to make decisions
- Learns from game outcomes
- Improves over time through experience

## Project Structure

```
.
├── connect4_game.py    # Game logic and rules
├── mcts.py             # Monte Carlo Tree Search implementation
├── agent.py            # RL Agent using MCTS
├── train.py            # Training script
├── ui.py               # Flask web server for UI
├── templates/
│   └── index.html      # Web UI template
├── requirements.txt    # Python dependencies
└── README.md          # This file
```

## Game Rules

- **Board**: 7 columns × 6 rows
- **Objective**: Connect 4 pieces horizontally, vertically, or diagonally
- **Turns**: Players alternate dropping pieces into columns
- **Win Conditions**: 
  - 4 in a row horizontally
  - 4 in a row vertically
  - 4 in a row diagonally (both directions)
- **Tie**: Board fills up without a winner

## Tips for Training

**Important Note**: The current implementation uses MCTS but doesn't actually "learn" from past games. The agent uses the same MCTS algorithm each time, so training more games won't improve performance. Instead:

1. **Increase MCTS iterations for stronger play**: This is the main way to improve the agent
   - `--iterations 1000`: Fast but weaker (good for testing)
   - `--iterations 2000`: Balanced (default, good for most use)
   - `--iterations 5000`: Strong but slower (best for competitive play)
   - `--iterations 10000`: Very strong but very slow

2. **Self-play results**: In self-play, you'll see ~50/50 win rates because both sides use the same algorithm. This is expected and normal.

3. **Checkpoints**: Checkpoints are saved to the `checkpoints/` directory to avoid cluttering your working directory. Use `--save-interval 0` to disable checkpoints.

4. **For actual learning**: To implement true learning (like AlphaZero), you'd need to add a neural network that learns from game outcomes. The current implementation is pure MCTS.

## Performance Notes

- Training time depends on `--iterations` and `--games`
- Higher iterations make each move stronger but slower
- For real-time play, 1000-2000 iterations is a good balance
- For maximum strength, use 5000+ iterations (but moves will be slower)

## References

- [Monte Carlo Tree Search Explained](https://www.harrycodes.com/blog/monte-carlo-tree-search)
- Connect4 game rules and mechanics
- UCB1 algorithm for exploration-exploitation balance

## License

This project is open source and available for educational purposes.

## Contributing

Feel free to improve the agent, add features, or optimize the code!


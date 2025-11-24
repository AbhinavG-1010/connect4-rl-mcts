"""
Web-based UI for playing Connect4 against the trained RL agent
Uses Flask to create a simple web interface
"""

from flask import Flask, render_template, request, jsonify
import json
from connect4_game import Connect4Game, Player
from agent import RLAgent
import os

app = Flask(__name__)

# Global agent instance
agent = None
current_game = None


def init_agent(agent_path='trained_agent.pkl'):
    """Initialize the agent"""
    global agent
    agent = RLAgent(mcts_iterations=2000, exploration_constant=1.414)
    if os.path.exists(agent_path):
        agent.load(agent_path)
        print(f"Loaded agent from {agent_path}")
    else:
        print("No trained agent found. Using default MCTS agent.")


@app.route('/')
def index():
    """Main game page"""
    return render_template('index.html')


@app.route('/api/new_game', methods=['POST'])
def new_game():
    """Start a new game"""
    global current_game
    current_game = Connect4Game()
    # Player 1 (AI) goes first, so AI makes the first move
    if agent:
        ai_column = agent.get_move(current_game, use_temperature=False)
        current_game.make_move(ai_column)
        return jsonify({
            'success': True,
            'board': current_game.board.tolist(),
            'game_over': current_game.game_over,
            'current_player': 'human',
            'ai_first_move': ai_column + 1
        })
    return jsonify({
        'success': True,
        'board': current_game.board.tolist(),
        'game_over': current_game.game_over,
        'current_player': 'human'
    })


@app.route('/api/make_move', methods=['POST'])
def make_move():
    """Make a move (human or AI)"""
    global current_game, agent
    
    if current_game is None:
        current_game = Connect4Game()
    
    data = request.json
    move_type = data.get('type')  # 'human' or 'ai'
    column = data.get('column')
    
    if move_type == 'human':
        # Human move
        if column is None:
            return jsonify({'success': False, 'error': 'Column not specified'})
        
        column = int(column) - 1  # Convert to 0-indexed
        
        if column < 0 or column >= 7:
            return jsonify({'success': False, 'error': 'Invalid column'})
        
        if not current_game.make_move(column):
            return jsonify({'success': False, 'error': 'Invalid move'})
        
        result = {
            'success': True,
            'board': current_game.board.tolist(),
            'game_over': current_game.game_over,
            'winner': None,
            'move_type': 'human',
            'column': column + 1
        }
        
        if current_game.game_over:
            if current_game.winner == Player.PLAYER2:
                result['winner'] = 'human'
            elif current_game.winner == Player.PLAYER1:
                result['winner'] = 'ai'
            else:
                result['winner'] = 'tie'
        
        # If game not over, AI makes a move
        if not current_game.game_over and agent:
            ai_column = agent.get_move(current_game, use_temperature=False)
            current_game.make_move(ai_column)
            
            result['ai_move'] = ai_column + 1
            result['board'] = current_game.board.tolist()
            result['game_over'] = current_game.game_over
            
            if current_game.game_over:
                if current_game.winner == Player.PLAYER1:
                    result['winner'] = 'ai'
                elif current_game.winner == Player.PLAYER2:
                    result['winner'] = 'human'
                else:
                    result['winner'] = 'tie'
        
        return jsonify(result)
    
    elif move_type == 'ai':
        # AI move only
        if not agent:
            return jsonify({'success': False, 'error': 'Agent not initialized'})
        
        ai_column = agent.get_move(current_game, use_temperature=False)
        current_game.make_move(ai_column)
        
        result = {
            'success': True,
            'board': current_game.board.tolist(),
            'game_over': current_game.game_over,
            'winner': None,
            'move_type': 'ai',
            'column': ai_column + 1
        }
        
        if current_game.game_over:
            if current_game.winner == Player.PLAYER1:
                result['winner'] = 'ai'
            elif current_game.winner == Player.PLAYER2:
                result['winner'] = 'human'
            else:
                result['winner'] = 'tie'
        
        return jsonify(result)
    
    return jsonify({'success': False, 'error': 'Invalid move type'})


@app.route('/api/get_state', methods=['GET'])
def get_state():
    """Get current game state"""
    global current_game
    
    if current_game is None:
        return jsonify({'success': False, 'error': 'No game in progress'})
    
    return jsonify({
        'success': True,
        'board': current_game.board.tolist(),
        'game_over': current_game.game_over,
        'winner': None if current_game.winner is None else ('ai' if current_game.winner == Player.PLAYER1 else 'human')
    })


if __name__ == '__main__':
    init_agent()
    print("Starting Flask server...")
    print("Open http://localhost:5000 in your browser to play!")
    app.run(debug=True, host='0.0.0.0', port=8000)


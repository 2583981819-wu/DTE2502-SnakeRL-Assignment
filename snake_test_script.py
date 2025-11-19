from game_environment import SnakeNumpy as Snake
import numpy as np
from agent import DeepQLearningAgent
import json

def load_agent(version='v17.1'):
    """Load trained agent from configuration and weight files"""
    with open(f'model_config/{version}.json', 'r', encoding='utf-8') as f:
        config = json.load(f)
    
    # Initialize agent with configuration parameters
    agent = DeepQLearningAgent(
        board_size=config['board_size'],
        frames=config['frames'],
        n_actions=config['n_actions'],
        buffer_size=config['buffer_size'],
        version=version
    )
    
    # Load pre-trained weights (use your actual final iteration number)
    try:
        # Update iteration to match your latest trained model
        agent.load_model(file_path=f'models/{version}', iteration=2000)  # Changed from 5000
        print(f"Successfully loaded model: {version}")
    except FileNotFoundError:
        print(f"Warning: Model files not found in models/{version}. Check path and iteration.")
    return agent, config

def test_agent(agent, config, auto_mode=True):
    """Test agent performance with visualization"""
    # Initialize test environment with matching parameters
    env = Snake(
        board_size=config['board_size'],
        frames=config['frames'],
        max_time_limit=config['max_time_limit'],
        games=1,
        frame_mode=False,
        obstacles=bool(config['obstacles']),
        version=config['version']
    )
    
    # Reset environment and get initial state
    state = env.reset()
    print("Game started! Press Ctrl+C to exit\n")
    env.print_game()  # Show initial state
    
    total_reward = 0
    step = 0
    
    try:
        while True:
            step += 1
            if auto_mode:
                # Agent selects action automatically with legal move filtering
                legal_moves = env.get_legal_moves()
                action = agent.move(state, legal_moves)[0]
                print(f"Step {step} - Agent action: {action} (0=right, 1=down, 2=left, 3=up)")
            else:
                # Manual control mode
                while True:
                    try:
                        action = int(input("Enter action [0-3]: "))
                        if action in [0, 1, 2, 3]:
                            break
                        print("Invalid action! Use 0(right), 1(down), 2(left), 3(up)")
                    except ValueError:
                        print("Input error! Enter an integer between 0-3")
            
            # Execute action and get new state
            state, reward, done, info, _ = env.step(action)
            total_reward += reward[0]
            
            # Display game status
            print(f"Reward: {reward[0]:.2f} | Total: {total_reward:.2f} | Length: {info['length'][0]} | Food eaten: {info['food'][0]}")
            env.print_game()  # Update visualization
            
            # Reset if game ends
            if done[0]:
                term_reasons = {1: 'win', 2: 'wall collision', 3: 'self collision', 4: 'time up', 5: 'time up (no food)'}
                reason = term_reasons.get(info['termination_reason'][0], 'unknown')
                print(f"\nGame Over! Reason: {reason} | Steps: {step} | Final Length: {info['length'][0]}\n")
                state = env.reset()
                total_reward = 0
                step = 0

    except KeyboardInterrupt:
        print("\nTesting terminated by user")

if __name__ == "__main__":
    # Update version to match your trained model's version
    version = 'v17.1'
    agent, config = load_agent(version=version)
    # Run in auto mode (agent plays autonomously)
    test_agent(agent, config, auto_mode=True)
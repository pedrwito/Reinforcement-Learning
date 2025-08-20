from pong_classes import SimplePong, QLearningAgent
import numpy as np
import matplotlib.pyplot as plt
import time
import sys

def train_ai_vs_ai(agent, num_games=500, show_progress=True):
    game = SimplePong()
    
    print("PONG ENTRENAMIENTO")
    print(f"Grid: {game.height}x{game.width}")
    print(f"Partidas: {num_games}")
    print("-" * 40)
    game_rewards = []
    win_rates = []
    epsilon_history = []
    
    start_time = time.time()
    
    for game_num in range(num_games):
        game.reset()
        game_reward = 0
        moves = 0
        max_moves = 100
        
        states_left = []
        actions_left = []
        rewards_left = []
        states_right = []
        actions_right = []
        rewards_right = []
        
        while moves < max_moves:
            state_left = game.get_state_for_player("left")
            state_right = game.get_state_for_player("right")
            
            action_left = agent.choose_action(state_left, training=True)
            action_right = agent.choose_action(state_right, training=True)
            
            states_left.append(state_left)
            actions_left.append(action_left)
            states_right.append(state_right)
            actions_right.append(action_right)
            
            _, reward_left, reward_right, done = game.step(action_left, action_right)
            
            rewards_left.append(reward_left)
            rewards_right.append(reward_right)
            game_reward += reward_left
            
            moves += 1
            
            if done:
                break
        
        for i in range(len(states_left)):
            next_state_left = states_left[i+1] if i+1 < len(states_left) else None
            next_state_right = states_right[i+1] if i+1 < len(states_right) else None
            
            agent.update_q_table(states_left[i], actions_left[i], rewards_left[i], next_state_left)
            agent.update_q_table(states_right[i], actions_right[i], rewards_right[i], next_state_right)
        
        agent.games_played += 1
        if len(rewards_left) > 0:
            final_reward = rewards_left[-1]
            if final_reward > 0:
                agent.points_won += 1
            elif final_reward < 0:
                agent.points_lost += 1
        
        agent.decay_epsilon()
        
        game_rewards.append(game_reward)
        stats = agent.get_stats()
        win_rates.append(stats['win_rate'])
        epsilon_history.append(agent.epsilon)
        
        if show_progress and (game_num + 1) % 50 == 0:
            elapsed_time = time.time() - start_time
            print(f"Partida {game_num + 1}/{num_games} - "
                  f"Win: {stats['win_rate']:.1f}% - "
                  f"Estados: {stats['q_table_size']} - "
                  f"Tiempo: {elapsed_time:.1f}s")
    
    agent.save_agent("pong_agent_trained.pkl")
    
    print("\nEntrenamiento completado!")
    final_stats = agent.get_stats()
    total_time = time.time() - start_time
    
    print(f"Partidas: {final_stats['games_played']}")
    print(f"Win rate: {final_stats['win_rate']:.1f}%") 
    print(f"Estados: {final_stats['q_table_size']}")
    print(f"Tiempo: {total_time:.1f}s")
    
    return game_rewards, win_rates, epsilon_history

def plot_training_results(rewards, win_rates, epsilon_history):
    plt.figure(figsize=(15, 5))
    
    plt.subplot(1, 3, 1)
    plt.plot(win_rates, color='blue', alpha=0.7)
    if len(win_rates) >= 50:
        window = 50
        moving_avg = [np.mean(win_rates[max(0, i-window):i+1]) for i in range(len(win_rates))]
        plt.plot(moving_avg, color='red', linewidth=2)
    plt.title('Win Rate')
    plt.xlabel('Partida')
    plt.ylabel('Win Rate (%)')
    plt.grid(True, alpha=0.3)
    plt.ylim(0, 100)
    
    plt.subplot(1, 3, 2)
    plt.hist(rewards, bins=20, alpha=0.7, color='green', edgecolor='black')
    plt.title('Recompensas')
    plt.xlabel('Recompensa')
    plt.ylabel('Frecuencia')
    plt.grid(True, alpha=0.3)
    
    plt.subplot(1, 3, 3)
    plt.plot(epsilon_history, color='orange', linewidth=2)
    plt.title('Epsilon')
    plt.xlabel('Partida')
    plt.ylabel('Epsilon')
    plt.grid(True, alpha=0.3)
    plt.ylim(0, 1)
    
    plt.tight_layout()
    plt.savefig('pong_training_results.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    print("Gráficos guardados")

def show_q_table_examples(agent, num_examples=3):
    print("\nEstrategias aprendidas:")
    if len(agent.q_table) == 0:
        print("No hay estrategias.")
        return
    
    sample_states = list(agent.q_table.keys())[:num_examples]
    action_names = ['STAY', 'UP', 'DOWN']
    
    for i, state in enumerate(sample_states):
        q_values = agent.q_table[state]
        best_action = np.argmax(q_values)
        print(f"Estado {i+1}: {action_names[best_action]} (Q={q_values[best_action]:.2f})")

def main(num_games=500):
    print("Iniciando entrenamiento...")
    
    learning_rate = 0.1
    discount_factor = 0.95
    epsilon_start = 1.0
    
    agent = QLearningAgent(
        learning_rate=learning_rate,
        discount_factor=discount_factor,
        epsilon=epsilon_start
    )
    
    print(f"Learning rate: {agent.lr}")
    print(f"Discount: {agent.gamma}")
    print(f"Epsilon: {agent.epsilon}")
    print()
    
    rewards, win_rates, epsilon_history = train_ai_vs_ai(
        agent, 
        num_games=num_games,
        show_progress=True
    )
    
    plot_training_results(rewards, win_rates, epsilon_history)
    show_q_table_examples(agent)
    
    print("\nListo para jugar!")

if __name__ == "__main__":
    # Obtener número de partidas desde línea de comandos
    num_games = 500  # default
    if len(sys.argv) > 1:
        try:
            num_games = int(sys.argv[1])
            print(f"Entrenando con {num_games} partidas (desde parámetro)")
        except ValueError:
            print("Parámetro inválido, usando 500 partidas por defecto")
    else:
        print("Usando 500 partidas por defecto")
        print("Uso: python pong_training.py [número_de_partidas]")
    
    main(num_games) 
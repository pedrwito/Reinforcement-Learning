from pong_classes import SimplePong, QLearningAgent
import numpy as np
import matplotlib.pyplot as plt
import time
import sys

def train_ai_vs_ai(num_games=500, show_progress=True):
    game = SimplePong()
    
    # CREAR DOS AGENTES SEPARADOS para competencia real
    agent_left = QLearningAgent(learning_rate=0.1, discount_factor=0.95, epsilon=1.0)
    agent_right = QLearningAgent(learning_rate=0.1, discount_factor=0.95, epsilon=1.0)
    
    total_rewards = []
    win_rates = []
    epsilon_history = []
    
    start_time = time.time()
    
    wins_left = 0
    wins_right = 0
    
    for game_num in range(num_games):
        game.reset()
        moves = 0
        max_moves = 100
        
        # Inicializar variables para el estado anterior
        prev_state_left = None
        prev_action_left = None
        prev_state_right = None
        prev_action_right = None
        
        while moves < max_moves:
            state_left = game.get_state_for_player("left")
            state_right = game.get_state_for_player("right")
            
            # Cada agente toma su propia decisión
            action_left = agent_left.choose_action(state_left, training=True)
            action_right = agent_right.choose_action(state_right, training=True)
            
            _, reward_left, reward_right, done = game.step(action_left, action_right)
            
            # Cada agente aprende de su propia experiencia
            if moves > 0:  # No hay estado anterior en el primer movimiento
                agent_left.update_q_table(prev_state_left, prev_action_left, reward_left, state_left)
                agent_right.update_q_table(prev_state_right, prev_action_right, reward_right, state_right)
            
            prev_state_left = state_left
            prev_action_left = action_left
            prev_state_right = state_right
            prev_action_right = action_right
            
            moves += 1
            
            if done:
                if game.score_left > game.score_right:
                    wins_left += 1
                else:
                    wins_right += 1
                break
        
        # Decaimiento de epsilon para ambos agentes
        agent_left.decay_epsilon()
        agent_right.decay_epsilon()
        
        # Calcular estadísticas
        total_games = game_num + 1
        win_rate = (wins_left / total_games) * 100
        total_rewards.append(wins_left - wins_right)  # Diferencia de puntuación
        win_rates.append(win_rate)
        epsilon_history.append(agent_left.epsilon)  # Usar epsilon del agente izquierdo
        
        if show_progress and (game_num + 1) % 50 == 0:
            elapsed = time.time() - start_time
            states_explored = len(agent_left.q_table) + len(agent_right.q_table)
            print(f"Partida {game_num + 1}/{num_games} - Win: {win_rate:.1f}% - Estados: {states_explored} - Tiempo: {elapsed:.1f}s")
    
    # Guardar solo el agente izquierdo (el que medimos)
    agent_left.save_agent("pong_agent_trained.pkl")
    print("Agente guardado en pong_agent_trained.pkl")
    
    elapsed_time = time.time() - start_time
    print("\nEntrenamiento completado!")
    print(f"Partidas: {num_games}")
    print(f"Win rate final: {win_rate:.1f}%")
    print(f"Agente izquierdo - Estados: {len(agent_left.q_table)}")
    print(f"Agente derecho - Estados: {len(agent_right.q_table)}")
    print(f"Tiempo: {elapsed_time:.1f}s")
    
    plot_training_results(total_rewards, win_rates, epsilon_history)
    show_q_table_examples(agent_left)
    
    return agent_left

def plot_training_results(rewards, win_rates, epsilon_history, avg_q_values=None, episode_lengths=None):
    plt.figure(figsize=(12, 5))
    
    # Solo dos gráficos: Win Rate y Epsilon
    plt.subplot(1, 2, 1)
    plt.plot(win_rates, 'b-', alpha=0.8, linewidth=2)
    if len(win_rates) >= 20:
        window = min(20, len(win_rates)//4)
        moving_avg = [np.mean(win_rates[max(0, i-window):i+1]) for i in range(len(win_rates))]
        plt.plot(moving_avg, 'r-', linewidth=3, label='Media movil')
        plt.legend()
    plt.title('Tasa de Victoria', fontsize=14)
    plt.xlabel('Episodio')
    plt.ylabel('Win Rate (%)')
    plt.grid(True, alpha=0.3)
    plt.ylim(0, 100)
    
    plt.subplot(1, 2, 2)
    plt.plot(epsilon_history, 'orange', linewidth=2)
    plt.title('Decaimiento de Epsilon', fontsize=14)
    plt.xlabel('Episodio')
    plt.ylabel('Epsilon (Exploracion)')
    plt.grid(True, alpha=0.3)
    plt.ylim(0, 1)
    
    plt.tight_layout()
    plt.savefig('pong_training_results.png', dpi=150, bbox_inches='tight')
    plt.show()
    
    print("\nResultados finales:")
    print(f"Win rate: {win_rates[-1]:.1f}%")
    print(f"Epsilon final: {epsilon_history[-1]:.3f}")
    print(f"Estados explorados: {len(set(rewards)) if rewards else 0}")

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
    print(f"Iniciando entrenamiento con {num_games} episodios...")
    print("-" * 40)
    print("Iniciando entrenamiento...")
    
    train_ai_vs_ai(
        num_games=num_games,
        show_progress=True
    )
    
    print("\nListo para jugar!")

if __name__ == "__main__":
    num_games = 500
    if len(sys.argv) > 1:
        try:
            num_games = int(sys.argv[1])
        except ValueError:
            print("Error: El número de partidas debe ser un entero")
            sys.exit(1)
    
    main(num_games) 
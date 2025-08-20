import numpy as np
import pickle
import os

#Construyo mi entorno custom
class SimplePong:
    def __init__(self):
        #Elijo una paleta de 3 espacios de largo (para abarcar angulos ene l golpe) y un tablero de 12x30.
        self.height = 12
        self.width = 30 
        self.paddle_size = 3
        self.reset()
        
    def reset(self):
        self.ball_x = self.width // 2
        self.ball_y = self.height // 2
        self.ball_dx = 1
        self.ball_dy = np.random.choice([-1, 1])
        
        self.paddle_left = self.height // 2
        self.paddle_right = self.height // 2
        
        self.score_left = 0
        self.score_right = 0
        
        return self.get_state()
    
    def get_state(self):
        return (self.ball_x, self.ball_y, self.ball_dx, self.ball_dy,
                self.paddle_left, self.paddle_right)
    
    def get_state_for_player(self, player):
        if player == "left":
            return (self.ball_x, self.ball_y, self.ball_dx, self.ball_dy, self.paddle_left)
        else:
            mirrored_ball_x = self.width - 1 - self.ball_x
            mirrored_dx = -self.ball_dx
            return (mirrored_ball_x, self.ball_y, mirrored_dx, self.ball_dy, self.paddle_right)
    
    def step(self, action_left, action_right):
        # Mover paletas
        paddle_min = 1
        paddle_max = self.height - 2
        
        if action_left == 1 and self.paddle_left > paddle_min:
            self.paddle_left -= 1
        elif action_left == 2 and self.paddle_left < paddle_max:
            self.paddle_left += 1
            
        if action_right == 1 and self.paddle_right > paddle_min:
            self.paddle_right -= 1
        elif action_right == 2 and self.paddle_right < paddle_max:
            self.paddle_right += 1
        
        # Mover pelota
        self.ball_x += self.ball_dx
        self.ball_y += self.ball_dy
        
        # Rebote en paredes
        if self.ball_y <= 0 or self.ball_y >= self.height - 1:
            self.ball_dy = -self.ball_dy
            self.ball_y = max(0, min(self.height - 1, self.ball_y))
        
        reward_left = 0
        reward_right = 0
        done = False
        
        if self.ball_x <= 0:
            hit_position = self.check_paddle_hit(self.ball_y, self.paddle_left)
            if hit_position is not None:
                self.ball_dx = -self.ball_dx
                self.ball_x = 1
                self.apply_angle(hit_position)
                reward_left = 1
                reward_right = -0.1
            else:
                self.score_right += 1
                reward_left = -10
                reward_right = 10
                done = True
        
        elif self.ball_x >= self.width - 1:
            hit_position = self.check_paddle_hit(self.ball_y, self.paddle_right)
            if hit_position is not None:
                self.ball_dx = -self.ball_dx
                self.ball_x = self.width - 2
                self.apply_angle(hit_position)
                reward_right = 1
                reward_left = -0.1
            else:
                self.score_left += 1
                reward_left = 10
                reward_right = -10
                done = True
        
        return self.get_state(), reward_left, reward_right, done
    
    def check_paddle_hit(self, ball_y, paddle_center):
        paddle_positions = [paddle_center - 1, paddle_center, paddle_center + 1]
        if ball_y in paddle_positions:
            return paddle_positions.index(ball_y)
        return None
    
    def apply_angle(self, hit_position):
        if hit_position == 0:
            self.ball_dy = -1
        elif hit_position == 2:
            self.ball_dy = 1


class QLearningAgent:
    def __init__(self, learning_rate=0.1, discount_factor=0.95, epsilon=1.0, epsilon_decay=0.995, epsilon_min=0.01):
        self.lr = learning_rate
        self.gamma = discount_factor
        self.epsilon = epsilon
        self.epsilon_decay = epsilon_decay
        self.epsilon_min = epsilon_min
        
        self.q_table = {}
        self.action_space = 3
        
        self.games_played = 0
        self.points_won = 0
        self.points_lost = 0
        
    def get_q_value(self, state, action):
        if state not in self.q_table:
            self.q_table[state] = np.zeros(self.action_space)
        return self.q_table[state][action]
    
    def set_q_value(self, state, action, value):
        if state not in self.q_table:
            self.q_table[state] = np.zeros(self.action_space)
        self.q_table[state][action] = value
    
    #Elijo una accion aleatoria si el valor aleatorio es menor a epsilon para hacer el entrenamiento epsilon-greedy 
    def choose_action(self, state, training=True):
        if training and np.random.random() < self.epsilon:
            return np.random.randint(self.action_space)
        else:
            if state not in self.q_table:
                return np.random.randint(self.action_space)
            return np.argmax(self.q_table[state])
        
    #Actualizo la tabla Q
    def update_q_table(self, state, action, reward, next_state):
        current_q = self.get_q_value(state, action)
        
        if next_state is not None:
            max_next_q = max([self.get_q_value(next_state, a) for a in range(self.action_space)])
        else:
            max_next_q = 0
        
        new_q = current_q + self.lr * (reward + self.gamma * max_next_q - current_q)
        self.set_q_value(state, action, new_q)
    
    def decay_epsilon(self):
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)
    
    def get_stats(self):
        if self.games_played > 0:
            win_rate = self.points_won / (self.points_won + self.points_lost) * 100 if (self.points_won + self.points_lost) > 0 else 0
        else:
            win_rate = 0
        
        return {
            'games_played': self.games_played,
            'points_won': self.points_won,
            'points_lost': self.points_lost,
            'win_rate': win_rate,
            'epsilon': self.epsilon,
            'q_table_size': len(self.q_table)
        }
    
    def save_agent(self, filename="pong_agent.pkl"):
        agent_data = {
            'q_table': self.q_table,
            'lr': self.lr,
            'gamma': self.gamma,
            'epsilon': self.epsilon,
            'epsilon_decay': self.epsilon_decay,
            'epsilon_min': self.epsilon_min,
            'games_played': self.games_played,
            'points_won': self.points_won,
            'points_lost': self.points_lost
        }
        
        with open(filename, 'wb') as f:
            pickle.dump(agent_data, f)
        print(f"Agente guardado en {filename}")
    
    @classmethod
    def load_agent(cls, filename="pong_agent.pkl"):
        if not os.path.exists(filename):
            return None
        
        with open(filename, 'rb') as f:
            agent_data = pickle.load(f)
        
        agent = cls(
            learning_rate=agent_data['lr'],
            discount_factor=agent_data['gamma'],
            epsilon=agent_data['epsilon'],
            epsilon_decay=agent_data['epsilon_decay'],
            epsilon_min=agent_data['epsilon_min']
        )
        
        agent.q_table = agent_data['q_table']
        agent.games_played = agent_data['games_played']
        agent.points_won = agent_data['points_won']
        agent.points_lost = agent_data['points_lost']
        
        return agent 
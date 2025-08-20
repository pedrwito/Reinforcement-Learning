import streamlit as st
import time
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from pong_classes import SimplePong, QLearningAgent
import streamlit.components.v1 as components

st.set_page_config(
    page_title="Pong vs IA",
    page_icon="🎮",
    layout="wide",
    initial_sidebar_state="expanded"
)

# CSS personalizado
st.markdown("""
<style>
    .main-header {
        background: linear-gradient(90deg, #1e3c72 0%, #2a5298 100%);
        padding: 1rem;
        border-radius: 10px;
        text-align: center;
        color: white;
        margin-bottom: 2rem;
    }
    
    .game-controls {
        background: #f0f2f6;
        padding: 1rem;
        border-radius: 10px;
        margin-bottom: 1rem;
    }
    
    .stats-box {
        background: #e8f4fd;
        padding: 1rem;
        border-radius: 10px;
        border-left: 5px solid #2e86de;
    }
    
    .score-display {
        font-size: 2rem;
        font-weight: bold;
        text-align: center;
        margin: 1rem 0;
    }
</style>
""", unsafe_allow_html=True)

def initialize_session_state():
    if 'game' not in st.session_state:
        st.session_state.game = SimplePong()
    
    if 'agent' not in st.session_state:
        st.session_state.agent = load_agent()
    
    if 'human_wins' not in st.session_state:
        st.session_state.human_wins = 0
        st.session_state.ai_wins = 0
        st.session_state.current_game = 0
        st.session_state.max_games = 5
        st.session_state.game_history = []
        
    if 'keyboard_action' not in st.session_state:
        st.session_state.keyboard_action = 0  # Para capturar teclas
        
    # Timer para acción automática de la IA
    if 'last_user_action_time' not in st.session_state:
        st.session_state.last_user_action_time = time.time()
        st.session_state.ai_auto_action_delay = 0.2  # 200ms

def load_agent():
    agent_files = [
        'pong_agent_trained.pkl',
        'pong_agent_checkpoint_500.pkl',
        'pong_agent_updated.pkl'
    ]
    
    for filename in agent_files:
        agent = QLearningAgent.load_agent(filename)
        if agent:
            return agent
    
    return QLearningAgent(epsilon=0.1)

def keyboard_listener():
    """Componente JavaScript para capturar teclas"""
    keyboard_js = """
    <script>
    let lastAction = 0;
    
    document.addEventListener('keydown', function(event) {
        let action = 0; // Default: stay
        
        switch(event.key) {
            case 'ArrowUp':
            case 'w':
            case 'W':
                action = 1; // UP
                event.preventDefault();
                break;
            case 'ArrowDown':
            case 's':
            case 'S':
                action = 2; // DOWN
                event.preventDefault();
                break;
            case ' ':
                action = 0; // STAY
                event.preventDefault();
                break;
        }
        
        if (action !== lastAction) {
            lastAction = action;
            // Enviar acción a Streamlit
            window.parent.postMessage({
                type: 'streamlit:setComponentValue',
                value: action
            }, '*');
        }
    });
    
    document.addEventListener('keyup', function(event) {
        if (['ArrowUp', 'ArrowDown', 'w', 'W', 's', 'S'].includes(event.key)) {
            lastAction = 0;
            window.parent.postMessage({
                type: 'streamlit:setComponentValue', 
                value: 0
            }, '*');
        }
    });
    
    // Hacer el documento focuseable
    document.body.tabIndex = 0;
    document.body.focus();
    </script>
    
    <div style="height: 1px; opacity: 0;">
        Controles de teclado activos - Usa ↑↓ o WS para moverte
    </div>
    """
    
    return components.html(keyboard_js, height=1)

def create_game_visualization(game):
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.set_xlim(0, game.width)
    ax.set_ylim(0, game.height)
    ax.set_aspect('equal')
    
    ax.set_facecolor('#001122')
    fig.patch.set_facecolor('#001122')
    
    # Grid más sutil para parecer continuo
    for i in range(game.width + 1):
        ax.axvline(x=i, color='#334455', linewidth=0.3, alpha=0.3)
    for i in range(game.height + 1):
        ax.axhline(y=i, color='#334455', linewidth=0.3, alpha=0.3)
    
    ax.axvline(x=game.width/2, color='white', linewidth=2, linestyle='--', alpha=0.7)
    
    # Paleta izquierda (humano) 
    paddle_left_positions = [
        game.paddle_left - 1,
        game.paddle_left,
        game.paddle_left + 1
    ]
    
    for i, pos in enumerate(paddle_left_positions):
        alpha = 1.0 if i == 1 else 0.8
        paddle_segment = patches.Rectangle(
            (0.1, pos + 0.1), 0.8, 0.8,
            linewidth=2, edgecolor='white', facecolor='#00aaff', alpha=alpha
        )
        ax.add_patch(paddle_segment)
    
    # Paleta derecha (IA)
    paddle_right_positions = [
        game.paddle_right - 1,
        game.paddle_right,
        game.paddle_right + 1
    ]
    
    for i, pos in enumerate(paddle_right_positions):
        alpha = 1.0 if i == 1 else 0.8
        paddle_segment = patches.Rectangle(
            (game.width - 0.9, pos + 0.1), 0.8, 0.8,
            linewidth=2, edgecolor='white', facecolor='#ff4444', alpha=alpha
        )
        ax.add_patch(paddle_segment)
    
    # Pelota
    ball = patches.Circle(
        (game.ball_x + 0.5, game.ball_y + 0.5), 0.3,
        linewidth=2, edgecolor='yellow', facecolor='white'
    )
    ax.add_patch(ball)
    
    # Sin ticks para parecer más continuo
    ax.set_xticks([])
    ax.set_yticks([])
    ax.invert_yaxis()
    
    ax.set_title(f'HUMANO {game.score_left} - {game.score_right} IA', 
                color='white', fontsize=16, fontweight='bold', pad=20)
    
    return fig

def play_turn(human_action, game, agent):
    state_ai = game.get_state_for_player("right")
    ai_action = agent.choose_action(state_ai, training=False)
    _, reward_human, reward_ai, done = game.step(human_action, ai_action)
    return done, reward_human, reward_ai

def main():
    initialize_session_state()
    
    game = st.session_state.game
    
    st.markdown(f"""
    <div class="main-header">
        <h1>PONG vs IA</h1>
        <p>Grid {game.height}×{game.width} - Paletas de 3 posiciones</p>
    </div>
    """, unsafe_allow_html=True)
    
    # Activar listener de teclado
    keyboard_action = keyboard_listener()
    
    # Sidebar con controles
    with st.sidebar:
        st.header("🎮 Controles del Juego")
        
        # Información del agente
        if st.session_state.agent:
            stats = st.session_state.agent.get_stats()
            st.markdown(f"""
            <div class="stats-box">
                <h4>🤖 Estado de la IA</h4>
                <p><strong>Estados aprendidos:</strong> {stats['q_table_size']:,}</p>
                <p><strong>Partidas jugadas:</strong> {stats['games_played']}</p>
                <p><strong>Win rate:</strong> {stats['win_rate']:.1f}%</p>
            </div>
            """, unsafe_allow_html=True)
        
        st.markdown("---")
        
        # Controles de acción
        human_action = 0  # Por defecto: stay
        
        st.subheader("🕹️ Tu movimiento:")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            move_up = st.button("⬆️ ARRIBA", use_container_width=True)
        
        with col2:
            stay = st.button("⏸️ QUIETO", use_container_width=True)
        
        with col3:
            move_down = st.button("⬇️ ABAJO", use_container_width=True)
        
        # Determinar acción de botones
        if move_up:
            human_action = 1
        elif move_down:
            human_action = 2
        
        st.markdown("---")
        
        # Botones de control del juego
        col1, col2 = st.columns(2)
        
        with col1:
            if st.button("🔄 REINICIAR JUEGO", use_container_width=True):
                st.session_state.game.reset()
                st.session_state.human_wins = 0
                st.session_state.ai_wins = 0
                st.session_state.current_game = 0
                st.session_state.game_history = []
                st.rerun()
        
        with col2:
            if st.button("🎲 NUEVA PARTIDA", use_container_width=True):
                st.session_state.game.reset()
                st.rerun()
        
        # Configuración
        st.markdown("---")
        st.subheader("⚙️ Configuración")
        
        st.session_state.max_games = st.slider(
            "Partidas por torneo:", 1, 10, st.session_state.max_games
        )
        
        auto_play = st.checkbox("🤖 Modo automático (IA vs IA)")
    
    # Área principal del juego
    col1, col2 = st.columns([2, 1])
    
    with col1:
        # Visualización del juego
        game_container = st.container()
        
        with game_container:
            # Marcador
            st.markdown(f"""
            <div class="score-display">
                👤 HUMANO {st.session_state.human_wins} - {st.session_state.ai_wins} IA 🤖
            </div>
            """, unsafe_allow_html=True)
            
            st.markdown(f"**Partida:** {st.session_state.current_game}/{st.session_state.max_games}")
            
            # Crear y mostrar visualización
            fig = create_game_visualization(st.session_state.game)
            st.pyplot(fig, use_container_width=True)
            plt.close(fig)  # Cerrar figura para liberar memoria
    
    with col2:
        # Panel de estadísticas y controles
        st.subheader("📊 Estadísticas")
        
        # Progreso del torneo
        if st.session_state.max_games > 0:
            progress = min(st.session_state.current_game / st.session_state.max_games, 1.0)
            st.progress(progress)
        
        # Historial de partidas
        if st.session_state.game_history:
            df = pd.DataFrame(st.session_state.game_history)
            st.subheader("📈 Historial")
            st.bar_chart(df.set_index('Partida')[['Humano', 'IA']])
        
        # Estado actual del juego
        st.subheader("🎯 Estado Actual")
        st.write(f"**Pelota:** ({st.session_state.game.ball_x}, {st.session_state.game.ball_y})")
        st.write(f"**Tu paleta:** {st.session_state.game.paddle_left}")
        st.write(f"**Paleta IA:** {st.session_state.game.paddle_right}")
        
        # Información de la próxima acción
        if human_action != 0:
            action_names = ["QUIETO", "ARRIBA", "ABAJO"]
            st.info(f"🎯 Próxima acción: **{action_names[human_action]}**")
    
    # Lógica del juego
    should_play = False
    user_took_action = False
    
    # Asegurar que human_action sea un entero válido
    if not isinstance(human_action, int) or human_action < 0 or human_action > 2:
        human_action = 0  # Default a QUIETO
    
    # Solo modo botones ahora
    should_play = move_up or move_down or stay or auto_play
    user_took_action = move_up or move_down or stay
    
    # Si el usuario tomó una acción, reiniciar el timer
    if user_took_action:
        st.session_state.last_user_action_time = time.time()
    
    # Timer automático: si NO es modo IA vs IA y han pasado 200ms sin acción del usuario
    current_time = time.time()
    time_since_last_action = current_time - st.session_state.last_user_action_time
    
    # Solo activar el timer automático si NO está en modo IA vs IA
    if not auto_play and time_since_last_action >= st.session_state.ai_auto_action_delay and not user_took_action:
        should_play = True
        human_action = 0  # El usuario queda quieto
        st.session_state.last_user_action_time = current_time  # Reiniciar timer
    
    if should_play:
        # En modo automático, la IA juega ambos lados
        if auto_play:
            human_action = st.session_state.agent.choose_action(
                st.session_state.game.get_state_for_player("left"), 
                training=False
            )
        
        # Jugar turno
        done, reward_human, reward_ai = play_turn(
            human_action, 
            st.session_state.game, 
            st.session_state.agent
        )
        
        # Verificar si terminó la partida
        if done:
            st.session_state.current_game += 1
            
            # Determinar ganador
            if reward_human > 0:
                st.session_state.human_wins += 1
                st.success("🎉 ¡PUNTO PARA TI!")
            else:
                st.session_state.ai_wins += 1
                st.error("🤖 Punto para la IA")
            
            # Guardar en historial
            st.session_state.game_history.append({
                'Partida': st.session_state.current_game,
                'Humano': 1 if reward_human > 0 else 0,
                'IA': 1 if reward_ai > 0 else 0
            })
            
            # Verificar fin del torneo
            if st.session_state.current_game >= st.session_state.max_games:
                st.balloons()
                
                if st.session_state.human_wins > st.session_state.ai_wins:
                    st.success("🏆 ¡FELICIDADES! ¡Ganaste el torneo!")
                elif st.session_state.ai_wins > st.session_state.human_wins:
                    st.info("🤖 La IA ganó el torneo, ¡pero fue una gran partida!")
                else:
                    st.warning("🤝 ¡Empate perfecto! Equilibrio total")
                
                # Opción para reiniciar
                if st.button("🚀 NUEVO TORNEO"):
                    st.session_state.human_wins = 0
                    st.session_state.ai_wins = 0
                    st.session_state.current_game = 0
                    st.session_state.game_history = []
                    st.session_state.game.reset()
                    st.rerun()
            else:
                # Continuar con la siguiente partida
                time.sleep(1)  # Pausa breve
                st.session_state.game.reset()
        
        # Refrescar la página para mostrar cambios
        st.rerun()
    
    # Instrucciones
    with st.expander("📖 Instrucciones"):
        st.markdown("""
        ### 🎮 Cómo jugar:
        
        1. **Objetivo:** Evita que la pelota pase por tu lado
        2. **Controles:** 
           - **Modo Teclado:** Usa ↑↓ o W/S (¡recomendado!)
           - **Modo Botones:** Haz clic en ARRIBA/ABAJO/QUIETO
        3. **Puntuación:** Ganas un punto cuando la pelota pasa por el lado de la IA
        4. **Torneo:** Juega el número de partidas configurado
        
        ### ⌨️ Controles de Teclado:
        
        - **↑ o W:** Mover paleta hacia arriba
        - **↓ o S:** Mover paleta hacia abajo
        - **Espacio:** Mantener paleta quieta
        - **Mantener presionado:** Movimiento continuo
        
        ### 🤖 Sobre la IA:
        
        - La IA fue entrenada con **Q-Learning** por 500 partidas
        - Aprende estrategias basadas en la posición de la pelota y paletas
        - Puede **aprender de tus movimientos** para mejorar
        
        ### Características:
        
        - Grid discreto grande y dinámico
        - Paletas de 3 posiciones para mejor control
        - Física de ángulos realista
        - Tiempo real con actualizaciones instantáneas
        - Estadísticas en vivo y historial
        - Modo automático para ver IA vs IA
        """)

if __name__ == "__main__":
    main() 
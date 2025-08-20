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
        

        
    if 'game_started' not in st.session_state:
        st.session_state.game_started = False
        
    if 'last_update_time' not in st.session_state:
        st.session_state.last_update_time = 0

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
    
    # Sistema de controles simplificado
    keyboard_action = 0  # Por defecto STAY
    
    # Sidebar con controles
    with st.sidebar:
        st.header("🎮 Controles del Juego")
        
        # Estado del juego
        if st.session_state.game_started:
            st.success("🎮 JUEGO EN CURSO")
        else:
            st.info("⏸️ JUEGO PAUSADO")
        
        # Solo modo botones para simplicidad
        st.markdown("**🕹️ Controles del Juego**")
        
        # Control del juego
        st.markdown("---")
        st.subheader("🎮 Control del Juego")
        
        col_start, col_pause, col_reset = st.columns(3)
        
        with col_start:
            if st.button("🚀 START", use_container_width=True, disabled=st.session_state.game_started):
                st.session_state.game_started = True
                st.session_state.last_update_time = time.time()
                st.rerun()
        
        with col_pause:
            if st.button("⏸️ PAUSE", use_container_width=True, disabled=not st.session_state.game_started):
                st.session_state.game_started = False
                st.rerun()
        
        with col_reset:
            if st.button("🔄 RESET", use_container_width=True):
                st.session_state.game = SimplePong()
                st.session_state.game_started = False
                st.session_state.human_wins = 0
                st.session_state.ai_wins = 0
                st.session_state.current_game = 0
                st.rerun()
        
        # Estado del juego
        if st.session_state.game_started:
            st.success("🎮 JUEGO EN MARCHA")
        else:
            st.info("⏸️ JUEGO PAUSADO - Presiona START para comenzar")
        
        st.markdown("---")
        
        # Controles simplificados
        human_action = 0  # Por defecto: stay
        
        st.info("No hacer clic = QUIETO en el medio")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            move_up = st.button("⬆️ ARRIBA", use_container_width=True, disabled=not st.session_state.game_started)
        
        with col2:
            stay = st.button("⏸️ QUIETO", use_container_width=True, disabled=not st.session_state.game_started)
        
        with col3:
            move_down = st.button("⬇️ ABAJO", use_container_width=True, disabled=not st.session_state.game_started)
        
        # Determinar acción
        if move_up:
            human_action = 1
        elif move_down:
            human_action = 2
        elif stay:
            human_action = 0
        
        st.markdown("---")
        
        # Solo botón esencial de IA vs IA
        auto_play = st.checkbox("🤖 Modo automático (IA vs IA)", disabled=not st.session_state.game_started)
    
    # Área principal del juego
    col1, col2 = st.columns([2, 1])
    
    with col1:
        # Visualización del juego
        game_container = st.container()
        
        with game_container:
            # Solo mostrar el juego sin marcadores redundantes
            fig = create_game_visualization(st.session_state.game)
            st.pyplot(fig, use_container_width=True)
            plt.close(fig)  # Cerrar figura para liberar memoria
    
    with col2:
        # Panel de estadísticas y controles
        st.subheader("📊 Estadísticas")
        
        # Progreso del torneo
        if st.session_state.max_games > 0:
            progress = min(1.0, st.session_state.current_game / st.session_state.max_games)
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
        
        # Indicador de acción actual
        if human_action == 1:
            st.success("⬆️ MOVIENDO ARRIBA")
        elif human_action == 2:
            st.error("⬇️ MOVIENDO ABAJO")
        elif human_action == 0 and st.session_state.game_started:
            st.info("⏸️ QUIETO")
    
    # Lógica del juego automático
    current_time = time.time()
    time_since_last_update = current_time - st.session_state.last_update_time
    
    # El juego se actualiza automáticamente cada 200ms cuando está iniciado (más rápido)
    should_update_game = (st.session_state.game_started and time_since_last_update >= 0.2)
    
    if should_update_game:
        # En modo automático, la IA juega ambos lados
        if auto_play:
            human_action = st.session_state.agent.choose_action(
                st.session_state.game.get_state_for_player("left"), 
                training=False
            )
        
        # Actualizar tiempo
        st.session_state.last_update_time = current_time
        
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
    
    # Auto-refresh cuando el juego está en marcha
    if st.session_state.game_started:
        time.sleep(0.1)  # Refresh cada 100ms (más fluido)
        st.rerun()
    
    # Instrucciones
    with st.expander("📖 Instrucciones"):
        st.markdown("""
        ### 🎮 Cómo jugar:
        
        1. **START:** Presiona el botón 🚀 START para iniciar el juego
        2. **Objetivo:** Evita que la pelota pase por tu lado
        3. **Controles:** 
           - **Haz clic** en ARRIBA/ABAJO/QUIETO para mover tu paleta
           - **No hacer nada = QUIETO** (la paleta se queda en el medio)
        4. **Automático:** La pelota se mueve sola cada 200ms 
        5. **IA vs IA:** Activa el modo automático para ver la IA jugar sola
        
        ### 🤖 Sobre la IA:
        
        - La IA fue entrenada con **Q-Learning** jugando contra sí misma
        - Aprende estrategias óptimas basadas en la experiencia
        - Se adapta y mejora mientras juegas contra ella
        """)

if __name__ == "__main__":
    main() 
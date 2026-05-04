import streamlit as st
from streamlit_autorefresh import st_autorefresh
import yfinance as yf
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from datetime import datetime

# --- CONFIGURACIÓN DE PANTALLA ---
st.set_page_config(page_title="Scalper Intraday NASDAQ", layout="wide", initial_sidebar_state="expanded")
st.markdown("""<style> .block-container { padding-top: 0rem; } </style>""", unsafe_allow_html=True)

# --- LISTA NASDAQ TOP 10 ---
STOCKS = {
    "Apple (AAPL)": "AAPL", "Microsoft (MSFT)": "MSFT", "Amazon (AMZN)": "AMZN",
    "Nvidia (NVDA)": "NVDA", "Google (GOOGL)": "GOOGL", "Meta (META)": "META",
    "Tesla (TSLA)": "TSLA", "Broadcom (AVGO)": "AVGO", "Costco (COST)": "COST",
    "Netflix (NFLX)": "NFLX"
}

# --- MOTOR DE CÁLCULOS AVANZADOS ---

def detect_pivots(df, window=3):
    """Identifica los puntos de giro (pivotes) locales"""
    highs, lows = [], []
    for i in range(window, len(df) - window):
        high_range = df['High'].iloc[i-window : i+window+1]
        low_range = df['Low'].iloc[i-window : i+window+1]
        if df['High'].iloc[i] == high_range.max(): highs.append(i)
        if df['Low'].iloc[i] == low_range.min(): lows.append(i)
    return highs, lows

def get_trendline_points(df, pivots, type='high'):
    """Decide si conectar mechas o cuerpos basándose en cuál domina"""
    wick_count = 0
    body_count = 0
    points_x = []
    points_y = []
    
    for i in pivots:
        row = df.iloc[i]
        if type == 'high':
            wick_val = row['High']
            body_val = max(row['Open'], row['Close'])
        else:
            wick_val = row['Low']
            body_val = min(row['Open'], row['Close'])
            
        # Si la diferencia entre mecha y cuerpo es mínima, consideramos que es un cuerpo
        diff = abs(wick_val - body_val)
        threshold = wick_val * 0.001 # Umbral del 0.1%
        
        if diff <= threshold:
            body_count += 1
            points_x.append(i)
            points_y.append(body_val)
        else:
            wick_count += 1
            points_x.append(i)
            points_y.append(wick_val)
            
    return points_x, points_y, "Mechas (Wicks)" if wick_count > body_count else "Cuerpos (Bodies)"

def fit_trendline(x_points, y_points, total_length):
    """Calcula la ecuación de la recta (y = mx + b) para la línea de tendencia"""
    if len(x_points) < 2:
        return [None] * total_length
    coeffs = np.polyfit(x_points, y_points, 1)
    m, b = coeffs
    return [m * x + b for x in range(total_length)]

def calc_stochastic(df, k_period=6, d_period=3):
    """Calcula el Oscilador Estocástico personalizado (6, 3, 3)"""
    low_min = df['Low'].rolling(window=k_period).min()
    high_max = df['High'].rolling(window=k_period).max()
    df['%K'] = 100 * (df['Close'] - low_min) / (high_max - low_min)
    df['%D'] = df['%K'].rolling(window=d_period).mean()
    return df

# --- INTERFAZ ---
with st.sidebar:
    st.subheader("Configuración")
    stock_choice = st.selectbox("Seleccionar Emisora", list(STOCKS.keys()))
    ticker = STOCKS[stock_choice]
    st.markdown(f"**Parámetros Estocástico:**\n- Periodo K: 6\n- K Smooth: 3\n- D Smooth: 3\n- Bandas: 80/50/20")
    st.info("El sistema busca cruces de sobreventa (<20) cerca de la línea de tendencia inferior.")

st.title(f"Análisis Intraday: {ticker}")

# --- AUTO-REFRESH CADA 30 SEGUNDOS ---
st_autorefresh(interval=30000, limit=None, key="datarefresh")

# --- DESCARGA Y PROCESAMIENTO DE DATOS ---
# Usamos intervalo de 5 minutos para los últimos 5 días (data intradía real)
@st.cache_data(ttl=30) # Caché de 30 segundos para no saturar Yahoo Finance
def get_data(ticker):
    return yf.download(ticker, period="1d", interval="5m", progress=False)

df = get_data(ticker)

if not df.empty:
   # 1. Limpiar MultiIndex si existe (error común de yfinance reciente)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.droplevel(1)
        
    # 2. Asegurar que el índice de tiempo tenga la zona horaria de Nueva York
    if df.index.tz is None:
        df.index = df.index.tz_localize('America/New_York')
    else:
        df.index = df.index.tz_convert('America/New_York')
        
    # 3. FILTRAR SÓLO HORARIO DE MERCADO (09:30 a 16:00 NY)
    # Esto elimina el ruido del pre-market y after-hours
    df = df.between_time('09:30', '16:00')
    
    # Mensaje si el mercado aún no abre
    if df.empty:
        st.warning("El mercado de Nueva York aún no ha abierto (09:30 AM EST). Por favor, espera.")
        st.stop()
        
    # 4. Continuar con el resto de los cálculos...
    df = calc_stochastic(df)
    df.dropna(inplace=True)
    
    last_row = df.iloc[-1]
    last_index = df.index.get_loc(df.index[-1])
    
    # 1. Detectar Pivotes
    highs_idx, lows_idx = detect_pivots(df, window=3)
    
    # 2. Generar Líneas de Tendencia
    hx, hy, h_type = get_trendline_points(df, highs_idx, 'high')
    lx, ly, l_type = get_trendline_points(df, lows_idx, 'low')
    
    trend_high = fit_trendline(hx, hy, len(df))
    trend_low = fit_trendline(lx, ly, len(df))
    
    # 3. LÓGICA DE SEÑAL (Cruce Estocástico + Tendencia)
    signal_triggered = False
    sl_price = 0
    tp_price = 0
    
    # Verificamos que haya suficientes datos Y que la línea de tendencia no sea nula (None)
    if len(df) >= 2 and trend_low[-1] is not None:
        prev_k = df['%K'].iloc[-2]
        curr_k = df['%K'].iloc[-1]
        curr_low_trend = trend_low[-1]
        distance_to_trend = ((last_row['Close'] - curr_low_trend) / curr_low_trend) * 100
        
        # Condición: Estocástico cruzó de abajo hacia arriba la línea de sobreventa (20) Y el precio está cerca de la tendencia baja (ej. a menos del 0.5%)
        if prev_k < 20 and curr_k >= 20 and distance_to_trend < 0.5 and distance_to_trend > -0.5:
            signal_triggered = True
            
            # Calcular Stop Loss y Take Profit
            # Stop Loss: Ligeramente por debajo del mínimo de giro (último pivot low) o tendencia baja
            if len(lows_idx) > 0:
                pivot_low_price = df['Low'].iloc[lows_idx[-1]]
            else:
                pivot_low_price = curr_low_trend
                
            sl_buffer = pivot_low_price * 0.001 # 0.1% de margen bajo el mínimo
            sl_price = pivot_low_price - sl_buffer
            risk_per_share = last_row['Close'] - sl_price
            tp_price = last_row['Close'] + (2 * risk_per_share) # Take Profit a 2x riesgo
    
    # --- GRÁFICOS PLOTLY ---
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.05, row_heights=[0.7, 0.3])
    
    # Subgráfica 1: Precio y Líneas de Trendline
    fig.add_trace(go.Candlestick(x=df.index, open=df['Open'], high=df['High'], low=df['Low'], close=df['Close'], 
                                 name="Precio", increasing_line_color='#0ecb81', decreasing_line_color='#f6465d'), row=1, col=1)
    
    if any(v is not None for v in trend_high):
        fig.add_trace(go.Scatter(x=df.index, y=trend_high, name=f"Tendencia Altos ({h_type})", mode='lines', line=dict(color='#f0b90b', width=2, dash='dot')), row=1, col=1)
    
    if any(v is not None for v in trend_low):
        fig.add_trace(go.Scatter(x=df.index, y=trend_low, name=f"Tendencia Bajos ({l_type})", mode='lines', line=dict(color='#3861fb', width=2, dash='dot')), row=1, col=1)
        
    # Dibujar SL y TP si hay señal
    if signal_triggered:
        fig.add_hline(y=sl_price, line_width=2, line_dash="dash", line_color="red", annotation_text=f"SL: ${sl_price:.2f}", annotation_position="top left", row=1, col=1)
        fig.add_hline(y=tp_price, line_width=2, line_dash="dash", line_color="green", annotation_text=f"TP: ${tp_price:.2f}", annotation_position="bottom left", row=1, col=1)

    # Subgráfica 2: Estocástico
    fig.add_trace(go.Scatter(x=df.index, y=df['%K'], name="%K (6,3)", line=dict(color='#eaecef', width=1.5)), row=2, col=1)
    fig.add_trace(go.Scatter(x=df.index, y=df['%D'], name="%D (3)", line=dict(color='#f0b90b', width=1.5)), row=2, col=1)
    
    # Bandas del Estocástico
    fig.add_hline(y=80, line_width=1, line_dash="solid", line_color="#f6465d", row=2, col=1)
    fig.add_hline(y=50, line_width=1, line_dash="solid", line_color="#848e9c", row=2, col=1)
    fig.add_hline(y=20, line_width=1, line_dash="solid", line_color="#0ecb81", row=2, col=1)
    
    # Estilo Dark Mode financiero
    fig.update_layout(
        template='plotly_dark', paper_bgcolor='#0b0e11', plot_bgcolor='#0b0e11',
        xaxis_rangeslider_visible=False, height=800, margin=dict(l=20, r=20, t=30, b=20),
        font=dict(color="#eaecef"), legend=dict(orientation="h", yanchor="bottom", y=1.02)
    )
    fig.update_yaxes(gridcolor='#2b3139')
    fig.update_xaxes(gridcolor='#2b3139', rangeslider_visible=False)
    
    st.plotly_chart(fig, use_container_width=True)
    
    # --- PANEL DE INFORMACIÓN Y SEÑALES ---
    col_info, col_signal = st.columns(2)
    
    with col_info:
        st.markdown("### Datos del Mercado")
        st.metric("Precio Actual", f"${last_row['Close']:.2f}")
        st.write(f"**Estocástico %K Actual:** {last_row['%K']:.1f}")
        st.write(f"**Tipo de Línea Detectada (Máx):** {h_type}")
        st.write(f"**Tipo de Línea Detectada (Mín):** {l_type}")
        
    with col_signal:
        st.markdown("### Sistema Automático")
        if signal_triggered:
            st.success(f"🚀 **SEÑAL DE COMPRA DETECTADA**")
            st.markdown(f"""
            * **Entrada:** ${last_row['Close']:.2f}
            * **Stop Loss:** ${sl_price:.2f} (Bajo mínimo de giro)
            * **Take Profit:** ${tp_price:.2f} (Riesgo/Beneficio 1:2)
            """)
        else:
            st.warning("⏳ Esperando señales... (Estocástico < 20 y cruce hacia arriba cerca de tendencia baja)")
            
    # Pie de página con tiempo de última actualización
    st.markdown(f"<p style='text-align: center; color: #848e9c; font-size: 0.8rem;'>Última actualización: {datetime.now().strftime('%H:%M:%S')} | Actualizando cada 30s</p>", unsafe_allow_html=True)

else:
    st.error("No se pudieron obtener los datos intradía. Yahoo Finance puede tener restricciones temporales o el mercado está cerrado.")
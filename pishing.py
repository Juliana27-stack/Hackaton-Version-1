import pandas as pd
import numpy as np
import json
import re
import matplotlib.pyplot as plt
import seaborn as sns
import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Dense, Embedding, LSTM, concatenate
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from sklearn.preprocessing import StandardScaler
import os

# ==========================================
# 🛡️ FASE 1 & 2: SEGURIDAD Y PRE-PROCESAMIENTO
# ==========================================

def anonimizar_regex(texto):
    """Limpia datos sensibles (PII) antes de cualquier procesamiento."""
    if not isinstance(texto, str): 
        return str(texto)
    # Oculta emails
    texto = re.sub(r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b', '<EMAIL>', texto)
    # Oculta tarjetas (grupos de 4 dígitos)
    texto = re.sub(r'\b(?:\d{4}[ -]?){3,4}\b', '<TARJETA>', texto) 
    # Oculta celulares (10 dígitos)
    texto = re.sub(r'\b\d{10}\b', '<CELULAR>', texto) 
    return texto

def analizar_sentimiento_local(texto):
    """
    NUEVA FUNCIÓN: Análisis de sentimientos SIN API (100% local)
    Detecta phishing y emociones usando reglas de NLP
    """
    if not isinstance(texto, str):
        texto = str(texto)
    
    texto_lower = texto.lower()
    
    # 🚨 DETECCIÓN DE PHISHING (Patrones sospechosos)
    patrones_phishing = [
        r'verifica.*cuenta',
        r'suspendid[ao].*cuenta',
        r'click.*enlace.*urgente',
        r'actualiza.*datos',
        r'premio.*ganaste',
        r'banco.*bloqueado',
        r'confirma.*identidad',
        r'datos.*bancarios',
        r'tarjeta.*expirada',
        r'acceso.*bloqueado',
        r'reclama.*dinero',
        r'transferencia.*pendiente'
    ]
    
    es_phishing = any(re.search(patron, texto_lower) for patron in patrones_phishing)
    
    # 😠 PALABRAS NEGATIVAS (Enojo/Frustración)
    palabras_negativas = [
        'molesto', 'enojado', 'furioso', 'indignado', 'horrible', 'pésimo',
        'malo', 'terrible', 'desastre', 'incompetente', 'fraude', 'estafa',
        'nunca', 'jamás', 'peor', 'decepcionado', 'frustrado', 'inaceptable',
        'demora', 'lento', 'problema', 'error', 'fallo', 'no funciona'
    ]
    
    # 😊 PALABRAS POSITIVAS (Satisfacción)
    palabras_positivas = [
        'gracias', 'excelente', 'bueno', 'perfecto', 'genial', 'increíble',
        'satisfecho', 'contento', 'feliz', 'agradecido', 'fantástico',
        'rápido', 'eficiente', 'profesional', 'maravilloso', 'óptimo'
    ]
    
    # ⚡ PALABRAS DE URGENCIA
    palabras_urgencia = [
        'urgente', 'rápido', 'inmediato', 'ahora', 'ya', 'pronto', 'cuanto antes'
    ]
    
    # CONTEO DE EMOCIONES
    score_neg = sum(1 for palabra in palabras_negativas if palabra in texto_lower)
    score_pos = sum(1 for palabra in palabras_positivas if palabra in texto_lower)
    score_urgencia = sum(1 for palabra in palabras_urgencia if palabra in texto_lower)
    
    # Signos de puntuación emocionales
    signos_enojo = texto.count('!') * 0.5 + texto.count('?!') * 2
    
    # CÁLCULO DEL SENTIMIENTO (0.0 a 1.0)
    score_total = score_pos - score_neg - signos_enojo - score_urgencia * 0.3
    
    # Normalizar entre 0 y 1
    sentimiento_valor = max(0.1, min(0.9, 0.5 + score_total * 0.1))
    
    # ETIQUETA HUMANA
    if es_phishing:
        etiqueta = "⚠️ Phishing Detectado"
        sentimiento_valor = 0.2  # Forzar bajo sentimiento
    elif sentimiento_valor < 0.3:
        etiqueta = "Muy Enojado"
    elif sentimiento_valor < 0.45:
        etiqueta = "Enojado"
    elif sentimiento_valor < 0.6:
        etiqueta = "Neutral"
    elif sentimiento_valor < 0.75:
        etiqueta = "Satisfecho"
    else:
        etiqueta = "Muy Feliz"
    
    return {
        "phishing": es_phishing,
        "sentimiento_valor": round(sentimiento_valor, 2),
        "sentimiento_etiqueta": etiqueta
    }

# ==========================================
# 🧠 FASE 3: REDES NEURONALES (KERAS)
# ==========================================

def preparar_datos_simulados(df):
    """Simula historial histórico para que la Red Neuronal pueda entrenar en la Demo."""
    np.random.seed(42)
    n = len(df)
    # Variables numéricas sintéticas (simulando base de datos interna)
    df['antiguedad_meses'] = np.random.randint(1, 48, n)
    df['tiempo_respuesta_hrs'] = np.random.randint(1, 72, n)
    # Target simulado (Riesgo histórico)
    df['target_churn_score'] = np.random.randint(0, 100, n) 
    return df

def entrenar_modelo_churn(df):
    print("🧠 Entrenando Red Neuronal Híbrida (Texto + Metadatos)...")
    
    # 1. Procesamiento de Texto (NLP)
    MAX_VOCAB = 5000
    MAX_LEN = 50
    tokenizer = Tokenizer(num_words=MAX_VOCAB, oov_token="<OOV>")
    tokenizer.fit_on_texts(df['Texto_Ticket'])
    X_text = pad_sequences(tokenizer.texts_to_sequences(df['Texto_Ticket']), maxlen=MAX_LEN, padding='post')
    
    # 2. Procesamiento de Datos Numéricos
    scaler = StandardScaler()
    df['sentimiento'] = df['sentimiento'].fillna(0.5)
    X_meta = scaler.fit_transform(df[['sentimiento', 'antiguedad_meses', 'tiempo_respuesta_hrs']])
    
    # 3. Target (Etiqueta para entrenar)
    y_churn = df['target_churn_score'].values
    
    # --- ARQUITECTURA DEL MODELO ---
    # Rama 1: Texto (LSTM)
    in_text = Input(shape=(MAX_LEN,))
    emb = Embedding(MAX_VOCAB, 16)(in_text)
    lstm = LSTM(32)(emb)
    
    # Rama 2: Metadatos (Dense)
    in_meta = Input(shape=(3,)) 
    dense_meta = Dense(16, activation='relu')(in_meta)
    
    # Fusión
    concat = concatenate([lstm, dense_meta])
    x = Dense(32, activation='relu')(concat)
    out_churn = Dense(1, activation='linear')(x)
    
    # Compilar y Entrenar
    model = Model(inputs=[in_text, in_meta], outputs=out_churn)
    model.compile(optimizer='adam', loss='mse')
    model.fit([X_text, X_meta], y_churn, epochs=5, batch_size=4, verbose=0)
    
    # Predicción Final
    print("✅ Modelo entrenado. Calculando riesgo real...")
    preds = model.predict([X_text, X_meta], verbose=0)
    df['Riesgo_Churn_IA'] = preds.flatten().clip(0, 100)
    
    return df

# ==========================================
# 💡 FASE 5: REGLAS DE NEGOCIO
# ==========================================

def generar_recomendacion(row):
    """Genera acciones para el Account Manager basado en Riesgo y Seguridad."""
    risk = row['Riesgo_Churn_IA']
    sent = row['sentimiento']
    
    # Lógica de Seguridad
    if row['phishing'] == True:
        return "🛑 BLOQUEAR: Amenaza de Phishing Detectada"
    
    # Lógica de Negocio
    if risk > 80:
        return "🚨 ALERTA CRÍTICA: Descuento + Visita Gerencial"
    elif risk > 60 and sent < 0.4:
        return "⚠️ ALERTA ALTA: Cliente molesto. Llamar hoy."
    elif risk > 40:
        return "👀 SEGUIMIENTO: Revisar tickets abiertos."
    else:
        return "✅ CLIENTE SEGURO: Ofrecer nuevos productos."

# ==========================================
# 🚀 EJECUCIÓN PRINCIPAL
# ==========================================

if __name__ == "__main__":
    try:
        print("📂 Iniciando sistema Vortex Sentinel (Modo Local - Sin API)...")
        
        # 1. CARGA DE DATOS
        filename = 'tickets_5000.csv'
        if not os.path.exists(filename):
            raise FileNotFoundError(f"¡Falta el archivo CSV! Asegúrate de tener '{filename}' en la carpeta.")

        df_full = pd.read_csv(filename)
        
        # Normalizar nombre de columna
        posibles_nombres = ['description', 'body', 'mensaje', 'ticket', 'comentario', 'Texto_Ticket', 'texto']
        col_encontrada = False
        for col in posibles_nombres:
            if col in df_full.columns:
                df_full.rename(columns={col: 'Texto_Ticket'}, inplace=True)
                col_encontrada = True
                break
        
        if not col_encontrada:
            print(f"❌ ERROR: No se encontró columna de texto. Columnas disponibles: {list(df_full.columns)}")
            print("💡 Renombra tu columna de tickets a 'Texto_Ticket'")
            exit()

        print(f"✅ Dataset cargado: {len(df_full)} registros.")

        # 2. MUESTREO PARA DEMO
        CANTIDAD_DEMO = 100 
        print(f"⚡ Modo Demo: Procesando muestra de {CANTIDAD_DEMO} tickets...")
        sample_n = min(CANTIDAD_DEMO, len(df_full))
        df = df_full.sample(n=sample_n, random_state=42).copy()

        # 3. ANÁLISIS DE SENTIMIENTOS (LOCAL - SIN API)
        print("🤖 Analizando sentimientos y detectando phishing (Modo Local)...")
        resultados_ia = df['Texto_Ticket'].apply(analizar_sentimiento_local)
        
        # Unir resultados al DataFrame
        df_resultados = pd.json_normalize(resultados_ia.tolist())
        df_resultados.index = df.index 
        df = pd.concat([df, df_resultados], axis=1)

        # Mapeo de columnas
        if 'sentimiento_valor' in df.columns:
            df['sentimiento'] = df['sentimiento_valor']
        else:
            df['sentimiento'] = 0.5 
            
        df['sentimiento'] = df['sentimiento'].fillna(0.5)

        # 4. ANONIMIZAR
        df['texto_anonimizado'] = df['Texto_Ticket'].apply(anonimizar_regex)

        # 5. ENTRENAR NEURAL NETWORK
        df = preparar_datos_simulados(df)
        df = entrenar_modelo_churn(df)

        # 6. GENERAR REPORTE
        df['Accion_Sugerida'] = df.apply(generar_recomendacion, axis=1)

        # --- MOSTRAR RESULTADOS ---
        cols_finales = ['Texto_Ticket', 'sentimiento_etiqueta', 'Riesgo_Churn_IA', 'Accion_Sugerida', 'phishing']
        
        print("\n" + "="*100)
        print("📊 REPORTE FINAL VORTEX SENTINEL - ANÁLISIS EN TIEMPO REAL")
        print("="*100)
        pd.set_option('display.max_colwidth', 60)
        print(df[cols_finales].head(20).to_string(index=False))
        
        # Estadísticas
        print("\n" + "="*100)
        print("📈 ESTADÍSTICAS DEL ANÁLISIS")
        print("="*100)
        print(f"🚨 Phishing detectado: {df['phishing'].sum()} tickets ({df['phishing'].sum()/len(df)*100:.1f}%)")
        print(f"😠 Clientes molestos (sent < 0.4): {(df['sentimiento'] < 0.4).sum()}")
        print(f"😊 Clientes satisfechos (sent > 0.7): {(df['sentimiento'] > 0.7).sum()}")
        print(f"⚠️ Riesgo alto (>60): {(df['Riesgo_Churn_IA'] > 60).sum()}")

        # --- GRÁFICOS ---
        print("\n📈 Generando Dashboard Visual...")
        try:
            plt.figure(figsize=(16, 10))
            
            # Gráfico 1: Distribución de Sentimientos
            plt.subplot(2, 2, 1)
            df['sentimiento_etiqueta'].value_counts().plot(kind='bar', color='skyblue')
            plt.title('Distribución de Emociones Detectadas', fontsize=14, fontweight='bold')
            plt.xlabel('Emoción')
            plt.ylabel('Cantidad de Tickets')
            plt.xticks(rotation=45)
            
            # Gráfico 2: Histograma de Riesgo
            plt.subplot(2, 2, 2)
            sns.histplot(df['Riesgo_Churn_IA'], bins=15, kde=True, color='salmon')
            plt.title('Distribución del Riesgo de Fuga (Churn)', fontsize=14, fontweight='bold')
            plt.xlabel('Nivel de Riesgo (0-100)')
            plt.ylabel('Cantidad de Tickets')
            
            # Gráfico 3: Sentimiento vs Riesgo
            plt.subplot(2, 2, 3)
            scatter = plt.scatter(df['sentimiento'], df['Riesgo_Churn_IA'], 
                                 c=df['phishing'].astype(int), cmap='RdYlGn_r', 
                                 s=100, alpha=0.6, edgecolors='black')
            plt.colorbar(scatter, label='Phishing (1=Sí, 0=No)')
            plt.title('Relación: Emoción vs Riesgo', fontsize=14, fontweight='bold')
            plt.xlabel('Sentimiento (0=Negativo, 1=Positivo)')
            plt.ylabel('Riesgo de Churn')
            plt.grid(alpha=0.3)
            
            # Gráfico 4: Acciones Recomendadas
            plt.subplot(2, 2, 4)
            df['Accion_Sugerida'].value_counts().plot(kind='barh', color='lightcoral')
            plt.title('Acciones Sugeridas por el Sistema', fontsize=14, fontweight='bold')
            plt.xlabel('Cantidad de Tickets')
            
            plt.tight_layout()
            plt.savefig('dashboard_vortex.png', dpi=150, bbox_inches='tight')
            print("✅ Dashboard guardado como 'dashboard_vortex.png'")
            plt.show()
            
            print("\n🎉 ¡SISTEMA EJECUTADO CORRECTAMENTE!")
            print("📁 Resultados guardados en 'dashboard_vortex.png'")
            
        except Exception as e:
            print(f"⚠️ Error al generar gráficos: {e}")

    except Exception as e:
        print(f"❌ ERROR CRÍTICO DEL SISTEMA: {e}")
        import traceback
        traceback.print_exc()
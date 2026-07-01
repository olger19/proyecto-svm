import streamlit as st
import pandas as pd
import numpy as np

# Importaciones de los módulos personalizados
from data_processing import load_data, prepare_features, split_and_scale_data
from model_training import train_svm_model, calculate_metrics
from visualization import create_3d_svm_plot, plot_confusion_matrix

# Configuración de página de Streamlit
st.set_page_config(
    page_title="Comparador SVM 3D - Clasificación de Tumores",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Estilo personalizado para mejorar la estética
st.markdown("""
    <style>
    .main-title {
        font-size: 2.5rem;
        font-weight: 700;
        color: #1E3A8A;
        margin-bottom: 0.5rem;
    }
    .subtitle {
        font-size: 1.1rem;
        color: #4B5563;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #F3F4F6;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 5px solid #2563EB;
        margin-bottom: 1rem;
    }
    .metric-value {
        font-size: 1.8rem;
        font-weight: bold;
        color: #1F2937;
    }
    .metric-label {
        font-size: 0.9rem;
        color: #6B7280;
    }
    </style>
""", unsafe_allow_html=True)

# Encabezado
st.markdown('<div class="main-title">Comparador SVM 3D: Clasificación de Tumores</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle">Visualización tridimensional interactiva y comparación entre Kernels Lineal y RBF (Dataset de Cáncer de Mama Wisconsin) - Estructura Modular</div>', unsafe_allow_html=True)

# -------------------------------------------------------------
# 1. Carga de Datos
# -------------------------------------------------------------
try:
    df = load_data("data.csv")
except Exception as e:
    st.error(f"Error al cargar data.csv: {e}")
    st.stop()

# -------------------------------------------------------------
# 2. Barra Lateral (Sidebar) - Controles de Configuración
# -------------------------------------------------------------
st.sidebar.header("Configuración del Modelo")

# Modo de características
feature_mode = st.sidebar.radio(
    "Selección de Características:",
    ("Manual (Elegir 3 variables)", "Reducción de Dimensionalidad (PCA 3D)")
)

# Obtener lista de columnas numéricas (excluyendo diagnosis y target)
numerical_cols = [col for col in df.columns if col not in ['diagnosis', 'target']]

selected_features = []
if feature_mode == "Manual (Elegir 3 variables)":
    st.sidebar.subheader("Selecciona 3 variables para los ejes:")
    
    # Defaults recomendados que separan bien
    col_x = st.sidebar.selectbox("Eje X (Característica 1):", numerical_cols, index=numerical_cols.index('radius_mean') if 'radius_mean' in numerical_cols else 0)
    col_y = st.sidebar.selectbox("Eje Y (Característica 2):", numerical_cols, index=numerical_cols.index('texture_mean') if 'texture_mean' in numerical_cols else 1)
    col_z = st.sidebar.selectbox("Eje Z (Característica 3):", numerical_cols, index=numerical_cols.index('area_mean') if 'area_mean' in numerical_cols else 3)
    
    selected_features = [col_x, col_y, col_z]
    
    # Validación
    if len(set(selected_features)) < 3:
        st.sidebar.warning("Por favor selecciona 3 variables distintas.")
        st.stop()
else:
    st.sidebar.info("PCA proyectará las 30 características originales en 3 componentes principales (PC1, PC2, PC3).")

# División de datos (Train/Test Split)
test_size = st.sidebar.slider("Tamaño del set de prueba (Test Size %):", 10, 50, 30, 5) / 100.0

st.sidebar.markdown("---")
st.sidebar.subheader("Hiperparámetros de SVM")

# Hiperparámetros Lineal
st.sidebar.markdown("**SVM Kernel Lineal**")
c_linear = st.sidebar.number_input(
    "C (Regularización - Lineal):",
    min_value=0.001, max_value=1000.0, value=1.0, step=0.1, format="%.3f"
)

# Hiperparámetros RBF
st.sidebar.markdown("---")
st.sidebar.markdown("**SVM Kernel RBF**")
c_rbf = st.sidebar.number_input(
    "C (Regularización - RBF):",
    min_value=0.001, max_value=1000.0, value=1.0, step=0.1, format="%.3f"
)

gamma_mode = st.sidebar.selectbox(
    "Gamma (RBF):",
    ["scale", "auto", "manual"]
)

if gamma_mode == "manual":
    gamma_rbf = st.sidebar.number_input(
        "Valor de Gamma:",
        min_value=0.0001, max_value=10.0, value=0.1, step=0.01, format="%.4f"
    )
else:
    gamma_rbf = gamma_mode

# -------------------------------------------------------------
# 3. Preparación de Datos y Modelado
# -------------------------------------------------------------
y = df['target'].values

# Preparar las características
X_raw, feature_names = prepare_features(df, feature_mode, selected_features)

# Split y Escalado
X_train_raw, X_test_raw, X_train_scaled, X_test_scaled, y_train, y_test, scaler = split_and_scale_data(
    X_raw, y, test_size=test_size
)

# Entrenar Modelos
svm_linear = train_svm_model('linear', c_linear, 'scale', X_train_scaled, y_train)
svm_rbf = train_svm_model('rbf', c_rbf, gamma_rbf, X_train_scaled, y_train)

# Evaluar Modelos (Obtener métricas y predicciones)
metrics_lin, y_pred_test_lin = calculate_metrics(svm_linear, X_test_scaled, y_test)
metrics_rbf, y_pred_test_rbf = calculate_metrics(svm_rbf, X_test_scaled, y_test)

# -------------------------------------------------------------
# 4. Renderizar Interfaz Principal (Pestañas)
# -------------------------------------------------------------
tab_viz, tab_metrics, tab_info = st.tabs([
    "Visualización 3D y Fronteras", 
    "Comparación de Métricas", 
    "Teoría y dataset"
])

# -------------------------------------------------------------
# PESTAÑA 1: Visualización 3D
# -------------------------------------------------------------
with tab_viz:
    st.markdown("### Fronteras de Decisión en el Espacio 3D")
    st.write("Usa el mouse para rotar, hacer zoom e interactuar con los gráficos. La superficie representa la frontera de decisión ($f(x) = 0$). Los puntos con bordes oscuros o de mayor tamaño representan los vectores de soporte.")
    
    # Columnas lado a lado para los gráficos
    col_plot1, col_plot2 = st.columns(2)
    
    with col_plot1:
        fig_lin = create_3d_svm_plot(
            svm_linear, X_train_raw, y_train, X_test_raw, y_test, scaler, feature_names,
            "SVM Kernel Lineal (Frontera Plana)"
        )
        st.plotly_chart(fig_lin, width='stretch')
        num_sv_lin = len(svm_linear.support_vectors_)
        st.info(f"**Vectores de soporte (Lineal):** {num_sv_lin} puntos ({num_sv_lin/len(X_train_scaled)*100:.1f}% de datos de entrenamiento)")
        
    with col_plot2:
        fig_rbf = create_3d_svm_plot(
            svm_rbf, X_train_raw, y_train, X_test_raw, y_test, scaler, feature_names,
            "SVM Kernel RBF (Frontera Curva)"
        )
        st.plotly_chart(fig_rbf, width='stretch')
        num_sv_rbf = len(svm_rbf.support_vectors_)
        st.info(f"**Vectores de soporte (RBF):** {num_sv_rbf} puntos ({num_sv_rbf/len(X_train_scaled)*100:.1f}% de datos de entrenamiento)")

# -------------------------------------------------------------
# PESTAÑA 2: Comparación de Métricas
# -------------------------------------------------------------
with tab_metrics:
    st.markdown("### Desempeño del Modelo en el Set de Prueba (Test)")
    
    # Armar DataFrame de comparación
    metrics_data = {
        "Métrica": ["Exactitud (Accuracy)", "Precisión (Maligno)", "Sensibilidad / Recall (Maligno)", "F1-Score (Maligno)"],
        "Kernel Lineal": [
            metrics_lin["accuracy"],
            metrics_lin["precision"],
            metrics_lin["recall"],
            metrics_lin["f1"]
        ],
        "Kernel RBF": [
            metrics_rbf["accuracy"],
            metrics_rbf["precision"],
            metrics_rbf["recall"],
            metrics_rbf["f1"]
        ]
    }
    metrics_df = pd.DataFrame(metrics_data)
    
    # Mostrar tarjetas de métricas destacadas
    col_m1, col_m2 = st.columns(2)
    
    with col_m1:
        st.markdown("#### Resumen Kernel Lineal")
        card_col1, card_col2 = st.columns(2)
        with card_col1:
            st.markdown(f"""
                <div class="metric-card">
                    <div class="metric-value">{metrics_lin["accuracy"]:.1%}</div>
                    <div class="metric-label">Exactitud (Test)</div>
                </div>
            """, unsafe_allow_html=True)
        with card_col2:
            st.markdown(f"""
                <div class="metric-card">
                    <div class="metric-value">{metrics_lin["recall"]:.1%}</div>
                    <div class="metric-label">Sensibilidad / Recall</div>
                </div>
            """, unsafe_allow_html=True)
            
    with col_m2:
        st.markdown("#### Resumen Kernel RBF")
        card_col3, card_col4 = st.columns(2)
        with card_col3:
            st.markdown(f"""
                <div class="metric-card" style="border-left-color: #F59E0B;">
                    <div class="metric-value">{metrics_rbf["accuracy"]:.1%}</div>
                    <div class="metric-label">Exactitud (Test)</div>
                </div>
            """, unsafe_allow_html=True)
        with card_col4:
            st.markdown(f"""
                <div class="metric-card" style="border-left-color: #F59E0B;">
                    <div class="metric-value">{metrics_rbf["recall"]:.1%}</div>
                    <div class="metric-label">Sensibilidad / Recall</div>
                </div>
            """, unsafe_allow_html=True)

    # Tabla comparativa completa
    st.markdown("#### Tabla Comparativa de Métricas")
    st.table(metrics_df.style.format({
        "Kernel Lineal": "{:.2%}",
        "Kernel RBF": "{:.2%}"
    }))

    # Matrices de confusión en columnas
    st.markdown("#### Matrices de Confusión (Datos de Prueba)")
    col_c1, col_c2 = st.columns(2)

    with col_c1:
        st.plotly_chart(plot_confusion_matrix(metrics_lin["confusion_matrix"], "Matriz de Confusión - Kernel Lineal"), width='stretch')
    with col_c2:
        st.plotly_chart(plot_confusion_matrix(metrics_rbf["confusion_matrix"], "Matriz de Confusión - Kernel RBF"), width='stretch')
        
    st.caption("Nota: La 'Sensibilidad (Recall)' mide la proporción de tumores malignos reales que fueron correctamente identificados por el modelo. En medicina, un alto recall es crítico para no dejar pacientes enfermos sin diagnosticar.")

# -------------------------------------------------------------
# PESTAÑA 3: Teoría y Dataset
# -------------------------------------------------------------
with tab_info:
    st.markdown("### Información del Dataset y Teoría SVM")
    
    col_t1, col_t2 = st.columns(2)
    
    with col_t1:
        st.markdown("""
        #### Sobre el Dataset
        El **Breast Cancer Wisconsin (Diagnostic) Dataset** contiene características calculadas a partir de imágenes digitalizadas de aspiración con aguja fina (FNA) de masas mamarias.
        *   **Instancias totales:** 569 pacientes.
        *   **Clases:** Maligno (M) y Benigno (B).
        *   **Atributos numéricos:** 30 descriptores que miden propiedades de los núcleos celulares, tales como:
            *   *Radio:* Promedio de distancias desde el centro a los puntos del perímetro.
            *   *Textura:* Desviación estándar de los valores de escala de grises.
            *   *Perímetro* y *Área*.
            *   *Suavidad (Smoothness):* Variación local en la longitud de los radios.
            *   *Concavidad* y *Puntos Cóncavos:* Severidad y número de porciones cóncavas del contorno.
        """)
    
    with col_t2:
        st.markdown(r"""
        #### Conceptos Clave de SVM
        *   **Hiperplano de Decisión:** La línea o plano que separa las clases en un espacio de características. SVM busca el hiperplano con el **máximo margen** posible.
        *   **Vectores de Soporte:** Son los puntos de datos más cercanos al hiperplano divisor. Son los únicos puntos que influyen en la posición y orientación del hiperplano; si quitas los demás puntos, el modelo no cambia.
        *   **Kernel Lineal:** Modela una frontera recta o plana. Funciona bien si las clases ya están limpiamente separadas de forma lineal.
        *   **Kernel RBF (Función de Base Radial):** Mapea los datos de forma implícita a un espacio de dimensiones infinitas donde se puedan separar con un plano. En el espacio original de 3D, esto se traduce en una frontera de decisión curva o esférica, permitiendo separar conjuntos complejos o concéntricos.
        *   **Hiperparámetro C:** Controla el equilibrio entre lograr un margen ancho y clasificar correctamente todos los puntos de entrenamiento. Un valor de C muy alto penaliza duramente las clasificaciones erróneas, creando una frontera compleja (riesgo de sobreajuste). Un valor bajo tolera errores a cambio de un margen más robusto.
        *   **Hiperparámetro Gamma ($\gamma$):** Define qué tan lejos llega la influencia de un solo punto de entrenamiento. Valores altos de gamma significan que solo los puntos cercanos influyen en la frontera, creando fronteras muy contorneadas y sensibles al ruido.
        """)

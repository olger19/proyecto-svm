import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

def load_data(filepath="data.csv"):
    """
    Carga el dataset Breast Cancer Wisconsin y realiza la limpieza inicial:
    - Remueve columnas espurias generadas por comas finales.
    - Elimina la columna identificadora 'id'.
    - Codifica la etiqueta diagnóstica (Maligno -> 1, Benigno -> 0).
    """
    df = pd.read_csv(filepath)
    # Eliminar columna Unnamed si existe
    df = df.loc[:, ~df.columns.str.contains('^Unnamed')]
    # Eliminar ID
    if 'id' in df.columns:
        df = df.drop(columns=['id'])
    # Mapear diagnosis a target numérico
    if 'diagnosis' in df.columns:
        df['target'] = df['diagnosis'].map({'M': 1, 'B': 0})
    return df

def prepare_features(df, mode, selected_features=None):
    """
    Prepara la matriz de características basándose en la configuración de la app:
    - Modo manual: Retorna un DataFrame con las 3 características elegidas.
    - Modo PCA: Escala los datos de las 30 características y las proyecta en 3 componentes principales.
    """
    numerical_cols = [col for col in df.columns if col not in ['diagnosis', 'target']]
    
    if mode == "Manual (Elegir 3 variables)":
        if not selected_features or len(selected_features) < 3:
            raise ValueError("Se requieren 3 características distintas para el modo manual.")
        X_raw = df[selected_features]
        feature_names = selected_features
    else:
        # Para PCA escalamos todas las columnas numéricas primero
        scaler_full = StandardScaler()
        X_scaled_full = scaler_full.fit_transform(df[numerical_cols])
        # Ejecutar PCA
        pca = PCA(n_components=3, random_state=42)
        X_proj = pca.fit_transform(X_scaled_full)
        X_raw = pd.DataFrame(X_proj, columns=['PC1', 'PC2', 'PC3'])
        feature_names = ['PC1', 'PC2', 'PC3']
        
    return X_raw, feature_names

def split_and_scale_data(X_raw, y, test_size=0.3):
    """
    Divide los datos en entrenamiento/prueba y realiza el escalado estándar,
    preservando los nombres de las columnas para evitar UserWarnings de sklearn.
    """
    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        X_raw, y, test_size=test_size, random_state=42, stratify=y
    )
    
    # Escalar
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_raw)
    X_test_scaled = scaler.transform(X_test_raw)
    
    # Convertir de vuelta a DataFrame para conservar nombres de columnas
    X_train_scaled_df = pd.DataFrame(X_train_scaled, columns=X_raw.columns)
    X_test_scaled_df = pd.DataFrame(X_test_scaled, columns=X_raw.columns)
    
    return X_train_raw, X_test_raw, X_train_scaled_df, X_test_scaled_df, y_train, y_test, scaler

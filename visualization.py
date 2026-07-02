import numpy as np
import pandas as pd
import plotly.graph_objects as go

def create_3d_grid_and_predictions(model, X_raw, scaler, feature_names, resolution=30):
    """
    Genera una malla 3D y calcula la predicción de la función de decisión para cada punto,
    preservando nombres de columnas para evitar warnings de escalado.
    """
    x_min, x_max = X_raw.iloc[:, 0].min(), X_raw.iloc[:, 0].max()
    y_min, y_max = X_raw.iloc[:, 1].min(), X_raw.iloc[:, 1].max()
    z_min, z_max = X_raw.iloc[:, 2].min(), X_raw.iloc[:, 2].max()
    
    # Añadir un margen del 10%
    x_range = np.linspace(x_min - 0.1*(x_max-x_min), x_max + 0.1*(x_max-x_min), resolution)
    y_range = np.linspace(y_min - 0.1*(y_max-y_min), y_max + 0.1*(y_max-y_min), resolution)
    z_range = np.linspace(z_min - 0.1*(z_max-z_min), z_max + 0.1*(z_max-z_min), resolution)
    
    grid_x, grid_y, grid_z = np.meshgrid(x_range, y_range, z_range)
    grid_points = np.c_[grid_x.ravel(), grid_y.ravel(), grid_z.ravel()]
    
    # Escalar usando DataFrame para preservar los nombres de columnas
    grid_df = pd.DataFrame(grid_points, columns=feature_names)
    grid_points_scaled = scaler.transform(grid_df)
    grid_points_scaled_df = pd.DataFrame(grid_points_scaled, columns=feature_names)
    
    dec_vals = model.decision_function(grid_points_scaled_df)
    dec_vals = dec_vals.reshape(grid_x.shape)
    
    return grid_x, grid_y, grid_z, dec_vals

def create_3d_svm_plot(model, X_train_raw, y_train, X_test_raw, y_test, scaler, feature_names, title):
    """
    Construye el gráfico 3D interactivo en Plotly que incluye puntos,
    vectores de soporte e isosuperficie de la frontera de decisión.
    """
    # Obtener malla de decisión
    grid_x, grid_y, grid_z, dec_vals = create_3d_grid_and_predictions(
        model, X_train_raw, scaler, feature_names
    )
    
    fig = go.Figure()
    
    # Dibujar los puntos del dataset (Benignos = Azul, Malignos = Rojo)
    for target_val, label, color in [(0, 'Benigno', '#2563EB'), (1, 'Maligno', '#DC2626')]:
        # Entrenamiento (círculos)
        train_mask = (y_train == target_val)
        fig.add_trace(go.Scatter3d(
            x=X_train_raw.iloc[train_mask, 0],
            y=X_train_raw.iloc[train_mask, 1],
            z=X_train_raw.iloc[train_mask, 2],
            mode='markers',
            marker=dict(size=4, color=color, opacity=0.8),
            name=f"{label} (Entrenamiento)",
            hovertemplate=f"<b>{label} (Train)</b><br>" + 
                          f"{feature_names[0]}: %{{x:.2f}}<br>" + 
                          f"{feature_names[1]}: %{{y:.2f}}<br>" + 
                          f"{feature_names[2]}: %{{z:.2f}}<extra></extra>"
        ))
        
        # Prueba (rombos)
        test_mask = (y_test == target_val)
        fig.add_trace(go.Scatter3d(
            x=X_test_raw.iloc[test_mask, 0],
            y=X_test_raw.iloc[test_mask, 1],
            z=X_test_raw.iloc[test_mask, 2],
            mode='markers',
            marker=dict(size=5, color=color, symbol='diamond', opacity=0.9, 
                        line=dict(color='white', width=1)),
            name=f"{label} (Prueba)",
            hovertemplate=f"<b>{label} (Test)</b><br>" + 
                          f"{feature_names[0]}: %{{x:.2f}}<br>" + 
                          f"{feature_names[1]}: %{{y:.2f}}<br>" + 
                          f"{feature_names[2]}: %{{z:.2f}}<extra></extra>"
        ))
        
    # Obtener vectores de soporte y des-escalarlos usando DataFrame
    sv_scaled = model.support_vectors_
    sv_df = pd.DataFrame(sv_scaled, columns=feature_names)
    sv_original = scaler.inverse_transform(sv_df)
    
    # Graficar vectores de soporte
    fig.add_trace(go.Scatter3d(
        x=sv_original[:, 0],
        y=sv_original[:, 1],
        z=sv_original[:, 2],
        mode='markers',
        marker=dict(
            size=7,
            color='rgba(0, 0, 0, 0)', 
            symbol='circle',
            line=dict(color='#111827', width=3), 
            opacity=1.0
        ),
        name="Vectores de Soporte",
        hovertemplate="<b>Vector de Soporte</b><br><extra></extra>"
    ))
    
    # Dibujar la frontera de decisión (Isosuperficie f(x) = 0)
    fig.add_trace(go.Isosurface(
        x=grid_x.flatten(),
        y=grid_y.flatten(),
        z=grid_z.flatten(),
        value=dec_vals.flatten(),
        isomin=0,
        isomax=0,
        surface_count=1,
        colorscale=[[0, '#F59E0B'], [1, '#F59E0B']], # Color ámbar sólido
        showscale=False,
        caps=dict(x_show=False, y_show=False, z_show=False),
        name="Frontera de Decisión",
        opacity=0.35
    ))
    
    # Diseño de la escena
    fig.update_layout(
        title=dict(text=title, font=dict(size=18, color='#1E3A8A')),
        margin=dict(l=0, r=0, b=0, t=40),
        scene=dict(
            xaxis_title=feature_names[0],
            yaxis_title=feature_names[1],
            zaxis_title=feature_names[2],
            xaxis=dict(gridcolor='#E5E7EB', backgroundcolor='#F9FAFB'),
            yaxis=dict(gridcolor='#E5E7EB', backgroundcolor='#F9FAFB'),
            zaxis=dict(gridcolor='#E5E7EB', backgroundcolor='#F9FAFB'),
        ),
        legend=dict(
            yanchor="top",
            y=0.95,
            xanchor="left",
            x=0.05,
            bgcolor="rgba(255, 255, 255, 0.7)"
        ),
        height=600
    )
    return fig

def plot_confusion_matrix(cm, title):
    """
    Genera un Heatmap interactivo de Plotly para la matriz de confusión.
    """
    fig = go.Figure(data=go.Heatmap(
        z=cm,
        x=['Benigno (Pred)', 'Maligno (Pred)'],
        y=['Benigno (Real)', 'Maligno (Real)'],
        colorscale='Blues',
        text=cm,
        texttemplate="%{text}",
        showscale=False
    ))
    fig.update_layout(
        title=title,
        height=300,
        margin=dict(l=40, r=40, b=40, t=60),
        xaxis_title="Predicción",
        yaxis_title="Clase Real"
    )
    return fig

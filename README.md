# Comparador SVM 3D: Clasificación de Tumores

Este proyecto es una aplicación web interactiva desarrollada en **Streamlit** y **Plotly** que permite visualizar y comparar el rendimiento de una Máquina de Vectores de Soporte (SVM) utilizando **Kernel Lineal** frente a **Kernel RBF** (Función de Base Radial) para la clasificación de tumores (benignos/malignos). 

Utiliza el dataset clásico **Breast Cancer Wisconsin (Diagnostic) Dataset** y está diseñado con fines didácticos y académicos para comprender de forma geométrica y estadística cómo funcionan las SVM en espacios de tres dimensiones.

---

## Características Principales

*   **Visualización 3D Interactiva:** Rotación, zoom e inspección de puntos de datos tridimensionales (entrenamiento y prueba) coloreados por diagnóstico.
*   **Representación de Fronteras de Decisión:**
    *   *Kernel Lineal:* Muestra el hiperplano plano de separación en 3D.
    *   *Kernel RBF:* Dibuja la isosuperficie curva de la frontera de decisión en 3D (donde la función de decisión es igual a cero).
*   **Identificación de Vectores de Soporte:** Resalta visualmente los puntos clave que definen el margen de cada clasificador.
*   **Ajuste de Hiperparámetros en Tiempo Real:** Controladores deslizantes para modificar la regularización ($C$), el parámetro $\gamma$ (Gamma) para RBF, y el tamaño del set de testeo.
*   **Selección de Características Flexible:**
    *   *Modo Manual:* Permite elegir cualquier combinación de 3 variables clínicas de las 30 disponibles en el dataset.
    *   *Modo PCA (3D):* Proyecta el dataset completo de 30 dimensiones a 3 componentes principales usando Análisis de Componentes Principales.
*   **Comparación de Métricas:** Tabla comparativa side-by-side y matrices de confusión interactivas (Accuracy, Precision, Recall y F1-score).

---

## Estructura del Proyecto

El código está refactorizado bajo una arquitectura modular limpia para facilitar su escalabilidad:

*   `app.py`: Script principal y orquestador de la interfaz de Streamlit.
*   `data_processing.py`: Carga, limpieza de datos, extracción de características (manual/PCA) y particionado/escalado estándar.
*   `model_training.py`: Entrenamiento de clasificadores SVM y cálculo de métricas de rendimiento.
*   `visualization.py`: Construcción de los gráficos interactivos 3D en Plotly, planos de separación y mapas de calor.
*   `requirements.txt`: Lista de dependencias del proyecto.
*   `data.csv`: Dataset original de Cáncer de Mama Wisconsin.
*   `.gitignore`: Exclusiones para repositorios Git (evita subir el entorno virtual `.venv` y archivos temporales).

---

## Guía de Instalación y Ejecución

Sigue estos pasos para clonar y ejecutar el proyecto localmente en tu máquina:

### Requisitos Previos
*   Tener instalado Python (versión 3.9 o superior recomendada).

### Paso 1: Clonar el proyecto e ingresar al directorio
```bash
git clone <url-de-tu-repositorio-en-github>
cd proyecto-svm
```

### Paso 2: Crear y Activar el Entorno Virtual
Crea un entorno aislado para no interferir con otras librerías globales de tu sistema:

*   **En Windows:**
    *   *Crear:*
        ```bash
        python -m venv .venv
        ```
    *   *Activar en PowerShell:*
        ```powershell
        .venv\Scripts\Activate.ps1
        ```
    *   *Activar en CMD (Símbolo del Sistema):*
        ```cmd
        .venv\Scripts\activate.bat
        ```

*   **En macOS/Linux:**
    *   *Crear:*
        ```bash
        python3 -m venv .venv
        ```
    *   *Activar:*
        ```bash
        source .venv/bin/activate
        ```

*(Sabrás que está activo porque aparecerá `(.venv)` al principio de tu línea de comandos).*

### Paso 3: Instalar las Dependencias
Con el entorno virtual activo, instala las librerías necesarias ejecutando:
```bash
pip install -r requirements.txt
```

### Paso 4: Iniciar la Aplicación
Lanza el servidor de Streamlit con el siguiente comando:
```bash
streamlit run app.py
```
*Si tienes problemas con las políticas de PowerShell en Windows, puedes iniciar directamente usando:*
```bash
.venv\Scripts\python -m streamlit run app.py
```

La aplicación se abrirá automáticamente en tu navegador web por defecto en la dirección:
👉 **`http://localhost:8501`**

---

## Conceptos Teóricos a Demostrar

1.  **Impacto de $C$:** Modifica el control deslizante de $C$ para observar cómo valores pequeños producen márgenes más anchos y toleran errores, mientras que valores altos ajustan la frontera estrictamente a los puntos de entrenamiento (riesgo de sobreajuste).
2.  **Efecto de $\gamma$:** En el Kernel RBF, aumenta Gamma para ver cómo la frontera se vuelve más local y compleja (creando formas orgánicas o "islas" alrededor de los puntos).
3.  **Importancia del Escalado:** El proyecto aplica `StandardScaler` de forma transparente. Esto asegura que variables con escalas grandes (como `area_mean` ~1000) no dominen sobre variables de escala pequeña (como `smoothness_mean` ~0.1).
4.  **PCA vs Variables Físicas:** Compara cómo la separación en PCA (que captura la mayor varianza combinada) suele ser más limpia y lineal que al seleccionar manualmente variables aisladas de forma intuitiva.

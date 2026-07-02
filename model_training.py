from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

def train_svm_model(kernel, C, gamma, X_train, y_train):
    """
    Entrenar un clasificador SVM con el kernel e hiperparámetros indicados.
    """
    model = SVC(kernel=kernel, C=C, gamma=gamma, random_state=42)
    model.fit(X_train, y_train)
    return model

def calculate_metrics(model, X_test, y_test):
    """
    Realizar predicciones y retorna un diccionario con las métricas de rendimiento y las predicciones hechas.
    """
    y_pred = model.predict(X_test)
    metrics = {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred, zero_division=0),
        "recall": recall_score(y_test, y_pred, zero_division=0),
        "f1": f1_score(y_test, y_pred, zero_division=0),
        "confusion_matrix": confusion_matrix(y_test, y_pred)
    }
    return metrics, y_pred

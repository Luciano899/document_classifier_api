# lib
import os
import pickle
import numpy as np
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, ConfusionMatrixDisplay
from sklearn.model_selection import train_test_split


def load_and_split_data(processed_path):
    """
    Carrega os dados processados e divide em treino e teste.
    
    Parametros:
        processed_path: Caminho dos dados processados
    
    Returns:
        tuple: (X_train, X_test, Y_train, Y_test)
    """
    X = np.load(os.path.join(processed_path, 'X.npy'))
    Y = np.load(os.path.join(processed_path, 'Y.npy'))
    
    X_train, X_test, Y_train, Y_test = train_test_split(
        X.reshape(len(X), -1), Y, test_size=0.2, random_state=42
    )
    
    print(f"Dados carregados e divididos: Treino={len(X_train)}, Teste={len(X_test)}")
    return X_train, X_test, Y_train, Y_test


def train_and_evaluate_model(X_train, Y_train, X_test, Y_test):
    """
    Treina o modelo Random Forest e avalia seu desempenho.
    
    Parametros:
        X_train, Y_train: Dados de treino
        X_test, Y_test: Dados de teste
    
    Returns:
        tuple: (modelo treinado, acurácia de teste)
    """
    # Treinar modelo
    model = RandomForestClassifier(
        n_estimators=200, max_depth=20, 
        random_state=42, n_jobs=-1
    )
    model.fit(X_train, Y_train)
    
    Y_pred = model.predict(X_test)
    pred_train = model.predict(X_train)
    
    # Métricas
    print("Training Accuracy:", accuracy_score(Y_train, pred_train))
    print("Accuracy:", accuracy_score(Y_test, Y_pred))
    
    # Matriz de confusão
    cm = confusion_matrix(Y_test, Y_pred)
    print("\nConfusion Matrix:")
    print(cm)
    
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=sorted(np.unique(Y_test)))
    disp.plot(cmap=plt.cm.Blues, values_format='d')
    plt.title('Confusion Matrix')
    plt.tight_layout()
    plt.show()
    
    print("\nClassification Report:")
    print(classification_report(Y_test, Y_pred))
    
    return model, accuracy_score(Y_test, Y_pred)


def train_document_classifier(processed_path):
    """
    Pipeline completo de treinamento do classificador de documentos.
    
    Parametros:
        processed_path: Caminho dos dados processados
    
    Returns:
        tuple: (modelo, acurácia de teste)
    """
    # Carregar e dividir dados
    X_train, X_test, Y_train, Y_test = load_and_split_data(processed_path)
    
    # Treinar e avaliar
    model, test_accuracy = train_and_evaluate_model(X_train, Y_train, X_test, Y_test)
    
    # Salvar modelo
    model_path = os.path.join(processed_path, 'document_classification_model_rfc.pkl')
    with open(model_path, 'wb') as f:
        pickle.dump(model, f)
    print(f"\nModelo salvo em: {model_path}")
    
    return model, test_accuracy


processed_path = r'C:\Users\lucia\Desktop\UFPI\pseudo-orientacao\processed_sample'
model, accuracy = train_document_classifier(processed_path)
print(f"\nTreinamento concluído! Acurácia: {accuracy:.4f}")
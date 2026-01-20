# lib
import pickle
import numpy as np

def classify_document(pre_processed_image: np.ndarray, model_path: str) -> tuple[str, float]:
    
    '''
    Classifica o documento com base na imagem pré-processada fornecida.

    Parâmetros:
    
    pre_processed_image : np.ndarray - Imagem do documento após pré-processamento.
    model_path : str - Caminho para o modelo treinado.

    Returns:
    
    tuple[str, float] - Tupla contendo a classe prevista e a confiança associada

    '''
    
    with open(model_path, 'rb') as f:
        model = pickle.load(f)

    image_reshaped = pre_processed_image.reshape(1, -1)

    probabilities = model.predict_proba(image_reshaped)

    conf = np.max(probabilities)
    class_index = np.argmax(probabilities)
    class_labels = model.classes_

    if conf < 0.75:
      predicted_class = 'Unknown'
      conf = 1.0
    else:
      predicted_class = model.classes_[class_index]

    return predicted_class, float(conf)
# lib
import numpy as np
from skimage.io import imread
from skimage.transform import resize
from skimage.feature import hog

def preprocess_image(image: np.ndarray) -> np.ndarray:
    '''
    Realiza o pré-processamento da imagem do documento para extração de características.

    Parâmetros:
    
    image : np.ndarray - Imagem do documento a ser pré-processada.
    
    Returns:

    np.ndarray - Vetor de características extraídas da imagem.
    '''
    # Redimensionar para o tamanho esperado
    image = resize(image, (150, 150), anti_aliasing=True)  

    # Extrator de características HOG
    features = hog(
        image,
        orientations=9,
        pixels_per_cell=(16, 16),
        cells_per_block=(2, 2),
        block_norm='L2-Hys',
        transform_sqrt=True,
        channel_axis=-1  # Especifica que o último eixo são os canais de cor (RGB)
    )
    
    return features
# lib
import os
import numpy as np
from skimage.io import imread
from skimage.transform import resize
from skimage.feature import hog


def extract_hog_features(image, target_size=(150, 150)):
    """
    Extrai características HOG de uma imagem.
    
    Parametros:
        image: Imagem de entrada
        target_size: Tamanho alvo para redimensionamento (largura, altura)
    
    Returns:
        Array numpy com as características HOG extraídas
    """
    # Redimensionar
    image = resize(image, target_size, anti_aliasing=True)
    
    # Extrator de características HOG
    features = hog(
        image,
        orientations=9,
        pixels_per_cell=(16, 16),
        cells_per_block=(2, 2),
        block_norm='L2-Hys',
        transform_sqrt=True,
        channel_axis=-1 
    )
    
    return features


def process_dataset(dataset_path, file_filter='_in.', image_extension='.jpg'):
    """
    Processa dataset de imagens extraindo características HOG.
    
    Parametros:
        dataset_path: Caminho para o dataset
        file_filter: Filtro para selecionar arquivos específicos
        image_extension: Extensão dos arquivos de imagem
    
    Returns:
        tuple: (X, Y) onde X são as características e Y são os rótulos
    """
    X = []  # características
    Y = []  # rótulos

    for folder in os.listdir(dataset_path):
        folder_path = os.path.join(dataset_path, folder)

        if os.path.isdir(folder_path):
            label = folder.split('_')[0]  # rótulo da classe
            print(f'Processando pasta: {folder} | rótulo: {label}')

            for file in os.listdir(folder_path):
                if file.lower().endswith(image_extension) and file_filter in file:
                    print(f'  Processando arquivo: {file}')
                    file_path = os.path.join(folder_path, file)
                    
                    # Ler imagem
                    image = imread(file_path)
                    
                    # Extrair características
                    features = extract_hog_features(image)
                    
                    X.append(features)
                    Y.append(label)

    X = np.array(X)
    Y = np.array(Y)
    
    print("Pré-processamento finalizado.")
    print("Shape X:", X.shape)
    print("Shape Y:", Y.shape)
    
    return X, Y


def save_processed_data(X, Y, output_path):
    """
    Salva os dados processados em arquivos .npy.
    
    Parametros:
        X: Array de características
        Y: Array de rótulos
        output_path: Caminho para salvar os dados processados
    """
    os.makedirs(output_path, exist_ok=True)
    
    np.save(os.path.join(output_path, 'X.npy'), X)
    np.save(os.path.join(output_path, 'Y.npy'), Y)
    
    print(f"Dados salvos em: {output_path}")


dataset_path = r'C:\Users\lucia\Desktop\UFPI\pseudo-orientacao\BID Reduce'
processed_path = r'C:\Users\lucia\Desktop\UFPI\pseudo-orientacao\processed_sample'

# Processar dataset
X, Y = process_dataset(dataset_path)

# Salvar dados processados
save_processed_data(X, Y, processed_path)
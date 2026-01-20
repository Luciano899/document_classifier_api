# lib
import os
import numpy as np
from skimage.io import imread
from skimage.transform import resize
from skimage.feature import hog

dataset_path = r'C:\Users\lucia\Desktop\UFPI\pseudo-orientacao\BID Reduce'
processed_path = r'C:\Users\lucia\Desktop\UFPI\pseudo-orientacao\processed_sample'

os.makedirs(processed_path, exist_ok=True) # criar pasta se não existir

X = []  # imagens
Y = []  # rótulos

for folder in os.listdir(dataset_path):
    folder_path = os.path.join(dataset_path, folder)

    if os.path.isdir(folder_path):
        label = folder.split('_')[0]  # rótulo da classe
        print(f'Processando pasta: {folder} | rótulo: {label}')

        for file in os.listdir(folder_path):
            if file.lower().endswith('.jpg') and '_in.' in file:
                print(f'  Processando arquivo: {file}')
                file_path = os.path.join(folder_path, file)
                # Ler imagem
                image = imread(file_path)

                # Redimensionar
                image = resize(image, (150, 150), anti_aliasing=True) # anti_aliasing para melhor qualidade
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
                X.append(features)
                Y.append(label)

X = np.array(X)
Y = np.array(Y)

print("Pré-processamento finalizado.")
print("Shape X:", X.shape)
print("Shape Y:", Y.shape)

np.save(os.path.join(processed_path, 'X.npy'), X)
np.save(os.path.join(processed_path, 'Y.npy'), Y)
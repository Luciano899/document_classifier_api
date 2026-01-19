# framework
from fastapi import FastAPI, UploadFile, File

# lib
from skimage.io import imread

# seus imports locais
from .src.preprocessingimage import preprocess_image
from .src.classifydocument import classify_document as classify_doc

app = FastAPI()

@app.post("/classifydocument")
async def classify_document(file: UploadFile = File(...)) -> dict:
  '''
  Classificação de documento a partir de uma imagem enviada via upload.

  Parametros:
  
  file : UploadFile - Imagem do documento a ser classificado.

  Returns:
  
  dict - Dicionário contendo a classe prevista e a confiança associada.
  '''
  image = imread(file.file)
  
  pre_processed_image = preprocess_image(image)
  
  predicted_class, confidence = classify_doc(pre_processed_image, model_path=r'C:\Users\lucia\Desktop\UFPI\pseudo-orientacao\processed_sample\document_classification_model_rfc.pkl')

  return {
    "class": predicted_class, 
    "conf": confidence
  }
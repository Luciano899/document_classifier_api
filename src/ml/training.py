from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, ConfusionMatrixDisplay
from sklearn.model_selection import train_test_split
import numpy as np
import os
import pickle
import matplotlib.pyplot as plt

processed_path = r'C:\Users\lucia\Desktop\UFPI\pseudo-orientacao\processed_sample'

model = RandomForestClassifier(n_estimators=200, max_depth=20, random_state=42, n_jobs=-1)
X = np.load(os.path.join(processed_path, 'X.npy')) 
Y = np.load(os.path.join(processed_path, 'Y.npy')) 

X_train, X_test, Y_train, Y_test = train_test_split(X.reshape(len(X), -1), Y, test_size=0.2, random_state=42)

# Features HOG já estão normalizadas, não dividir por 255
model.fit(X_train, Y_train)
Y_pred = model.predict(X_test)

pred_train = model.predict(X_train)
print("Training Accuracy:", accuracy_score(Y_train, pred_train))

print("Confusion Matrix:")
cm = confusion_matrix(Y_test, Y_pred)
print(cm)

# Visualizar a matriz de confusão
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=sorted(np.unique(Y)))
disp.plot(cmap=plt.cm.Blues, values_format='d')
plt.title('Confusion Matrix')
plt.tight_layout()
plt.show()

print("\nClassification Report:")
print(classification_report(Y_test, Y_pred))
print("Accuracy:", accuracy_score(Y_test, Y_pred))


# salvar o modelo treinado
with open(os.path.join(processed_path, 'document_classification_model_rfc.pkl'), 'wb') as f:
    pickle.dump(model, f)
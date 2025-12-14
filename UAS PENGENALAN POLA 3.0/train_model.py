import os
import numpy as np
import joblib
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from preprocessing_glcm import preprocess_image, DISTANCES, ANGLES, PROPS, IMG_SIZE

DATA_DIR = "dataset/train"
MODEL_PATH = "glcm_svm_model.joblib"

def load_dataset():
    X = []
    y = []
    classes = sorted(os.listdir(DATA_DIR))
    for cls in classes:
        class_path = os.path.join(DATA_DIR, cls)
        if not os.path.isdir(class_path):
            continue
        for file in os.listdir(class_path):
            if file.lower().endswith(('.jpg', '.png', '.jpeg')):
                img_path = os.path.join(class_path, file)
                try:
                    features = preprocess_image(img_path)
                    X.append(features)
                    y.append(cls)
                except:
                    print("Error membaca:", img_path)
    return np.array(X), np.array(y), classes

if __name__ == "__main__":
    print("[1] Loading dataset...")
    X, y, classes = load_dataset()
    print("Total data :", len(X))
    print("Kelas      :", classes)
    print("Feature dim:", X.shape)
    # Gunakan semua 12 sampel untuk training (tidak ada split test)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    label_encoder = LabelEncoder()
    y_encoded = label_encoder.fit_transform(y)
    model = SVC(probability=True)
    print("[2] Training model...")
    model.fit(X_scaled, y_encoded)
    print(f"[3] Model trained on all {len(X)} samples (no evaluation on test set)")
    model_pack = {
        "model": model,
        "scaler": scaler,
        "label_encoder": label_encoder,
        "classes": classes,
        "distances": DISTANCES,
        "angles": ANGLES,
        "props": PROPS,
        "img_size": IMG_SIZE
    }
    joblib.dump(model_pack, MODEL_PATH)
    print("\n[4] Model saved as:", MODEL_PATH)

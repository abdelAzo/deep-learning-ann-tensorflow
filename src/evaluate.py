import numpy as np
from tensorflow.keras.models import load_model
from sklearn.metrics import classification_report, confusion_matrix
from data_loader import load_data

def main():
    _, X_test, _, y_test = load_data()

    model = load_model("results/ann_breast_cancer_model.h5")

    y_pred_prob = model.predict(X_test)
    y_pred = (y_pred_prob > 0.5).astype(int)

    print("ANN Evaluation Results")
    print(classification_report(y_test, y_pred))

    print("Confusion Matrix")
    print(confusion_matrix(y_test, y_pred))

if __name__ == "__main__":
    main()

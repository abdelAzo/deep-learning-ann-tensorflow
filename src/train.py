from tensorflow.keras.callbacks import EarlyStopping
from data_loader import load_data
from model import build_ann
import os

def main():
    os.makedirs("results", exist_ok=True)

    X_train, X_test, y_train, y_test = load_data()

    model = build_ann(input_dim=X_train.shape[1], lr=0.001)

    early_stop = EarlyStopping(
        monitor='val_loss',
        patience=10,
        restore_best_weights=True
    )

    model.fit(
        X_train, y_train,
        validation_split=0.2,
        epochs=100,
        batch_size=16,
        callbacks=[early_stop],
        verbose=1
    )

    model.save("C:/Users/KONDAGO AZIZE/Desktop\Github projects/deep-learning-ann-tensorflow\results/ann_breast_cancer_model.h5")

if __name__ == "__main__":
    main()

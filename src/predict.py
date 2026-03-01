

import joblib
import numpy as np


def load_model(model_path, scaler_path):
    model = joblib.load(model_path)
    scaler = joblib.load(scaler_path)
    return model, scaler


def predict(model, scaler, input_features):
    features = np.array(input_features).reshape(1, -1)
    features = scaler.transform(features)
    prediction = model.predict(features)
    return int(prediction[0])


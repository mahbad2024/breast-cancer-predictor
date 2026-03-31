from flask import Flask, request, jsonify, render_template
import joblib
import numpy as np

app = Flask(__name__)

#Load model and scaler
model = joblib.load("model.pkl")
scaler = joblib.load("scaler.pkl")

@app.route('/')
def home():
    return "Breast Cancer Prediction API is runnimg"

@app.route('/app')
def webapp():
    return render_template("index.html")

@app.route('/predict', methods=['POST'])
def predict():
    data = request.json['features']

    # Convert to numpy array
    features = np.array(data).reshape(1, -1)

    # Scale features
    features_scaled = scaler.transform(features)

    # Prediction
    prediction = model.predict(features_scaled)
    probability = model.predict_proba(features_scaled)

    return jsonify({
        'prediction': int(prediction[0]),
        'probability': probability.tolist()
    })


if __name__ == "__main__":
    app.run(debug=True, port=5006)
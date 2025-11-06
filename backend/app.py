from flask import Flask, request, jsonify
from flask_cors import CORS
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch
import os

app = Flask(__name__)
CORS(app)  # Allow frontend access

# ✅ Local paths to your trained model and tokenizer
base_dir = os.path.dirname(os.path.abspath(__file__))
model_path = os.path.join(base_dir, "fake_news_model_transformer")
tokenizer_path = os.path.join(base_dir, "vectorizer_transformer")

# Normalize paths for Windows
model_path = model_path.replace("\\", "/")
tokenizer_path = tokenizer_path.replace("\\", "/")

tokenizer = AutoTokenizer.from_pretrained(tokenizer_path, local_files_only=True)
model = AutoModelForSequenceClassification.from_pretrained(model_path, local_files_only=True)


# ✅ Load the model & tokenizer
tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)
model = AutoModelForSequenceClassification.from_pretrained(model_path)
model.eval()

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)

def predict_headline(text):
    inputs = tokenizer(text, return_tensors="pt", truncation=True, padding=True, max_length=128)
    inputs = {k: v.to(device) for k, v in inputs.items()}
    with torch.no_grad():
        outputs = model(**inputs)
    probs = torch.nn.functional.softmax(outputs.logits, dim=1)
    pred = torch.argmax(probs, dim=1).item()
    confidence = probs[0][pred].item()
    return ("Real" if pred == 1 else "Fake"), confidence

@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json()
    headline = data.get("headline")
    if not headline:
        return jsonify({"error": "Missing 'headline' in request"}), 400
    label, confidence = predict_headline(headline)
    return jsonify({
        "headline": headline,
        "prediction": label,
        "confidence": confidence
    })

@app.route("/")
def home():
    return "📰 Fake News Detection API is running!"

if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5000)


# from flask import Flask, request, jsonify
# from flask_cors import CORS
# from transformers import AutoTokenizer, AutoModelForSequenceClassification
# import torch

# app = Flask(__name__)
# CORS(app)

# model_path = "E:\lime-fake-news-detector\backend\fake_news_model_transformer"
# tokenizer_path = "E:\lime-fake-news-detector\backend\vectorizer_transformer"

# model = AutoModelForSequenceClassification.from_pretrained(model_path)
# tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)
# model.eval()

# device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# model.to(device)

# def predict_headline(text):
#     inputs = tokenizer(text, return_tensors="pt", truncation=True, padding=True, max_length=128)
#     inputs = {k: v.to(device) for k, v in inputs.items()}
#     with torch.no_grad():
#         outputs = model(**inputs)
#     probs = torch.nn.functional.softmax(outputs.logits, dim=1)
#     pred = torch.argmax(probs, dim=1).item()
#     confidence = probs[0][pred].item()
#     return ("Real" if pred == 1 else "Fake"), confidence

# @app.route("/predict", methods=["POST"])
# def predict():
#     data = request.get_json()
#     headline = data.get("headline")
#     if not headline:
#         return jsonify({"error": "Missing 'headline' in request"}), 400
#     label, confidence = predict_headline(headline)
#     return jsonify({
#         "headline": headline,
#         "prediction": label,
#         "confidence": confidence
#     })

# @app.route("/")
# def home():
#     return "📰 Fake News Detection Transformer API is running!"

# if __name__ == "__main__":
#     app.run(debug=True, host="0.0.0.0", port=5000)





# from flask import Flask, request, jsonify
# import joblib, os
# from lime.lime_text import LimeTextExplainer
# from flask_cors import CORS
# app = Flask(__name__)
# CORS(app, origins=["http://localhost:3000"])  # allow frontend to communicate with backend


# BASE_DIR = os.path.dirname(__file__)
# model = joblib.load(os.path.join(BASE_DIR, "fake_news_model.pkl"))
# vectorizer = joblib.load(os.path.join(BASE_DIR, "vectorizer.pkl"))
# explainer = LimeTextExplainer(class_names=["fake", "real"])

# @app.route('/')
# def home():
#     return {"message": "Fake News Detection API is running."}

# @app.route('/predict', methods=['POST'])
# def predict():
#     data = request.json or {}
#     text = data.get("headline", "")

#     if not text or not text.strip():
#         return jsonify({"error": "No text provided."}), 400

#     # Model prediction
#     pred_proba = model.predict_proba(vectorizer.transform([text]))[0]
#     prediction = "real" if pred_proba[1] > 0.5 else "fake"

#     # LIME explanation
#     exp = explainer.explain_instance(
#         text,
#         lambda x: model.predict_proba(vectorizer.transform(x)),
#         num_features=5
#     )
#     explanation = exp.as_list()

#     return jsonify({
#         "prediction": prediction,
#         "confidence": float(max(pred_proba)),
#         "explanation": explanation
#     })

# if __name__ == "__main__":
#     app.run(debug=True, host='0.0.0.0', port=5000)

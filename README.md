📰 Fake News Detection using Transformers (DistilBERT)
🔍 Overview

This project is an AI-powered Fake News Detection System that uses a fine-tuned DistilBERT Transformer model to classify news articles as Real or Fake.
It includes a Flask backend for API serving and a React frontend for interactive user testing.

🚀 Features

✅ Transformer-based classification using DistilBERT
✅ Fine-tuned on Kaggle’s Fake & True News Dataset
✅ REST API built with Flask
✅ Modern React.js frontend
✅ Visual confidence scores and predictions
✅ Deployed-ready for local or cloud hosting

🧠 Model Architecture

The model was fine-tuned from DistilBERT-base-uncased using the Kaggle dataset:

Dataset: Fake and True News Dataset

Task: Binary Classification (Fake = 0, Real = 1)

Framework: 🤗 Hugging Face Transformers

Optimizer: AdamW

Epochs: 2

Max sequence length: 128

📂 Project Structure
lime-fake-news-detector/
│
├── backend/
│   ├── app.py                      # Flask API
│   ├── train_transformer.py        # Model training script
│   ├── requirements.txt            # Backend dependencies
│   ├── data/
│   │   ├── Fake.csv
│   │   └── True.csv
│   ├── fake_news_model_transformer/  # Trained model files
│   └── vectorizer_transformer/       # Tokenizer files
│
├── frontend/
│   ├── pages/
│   │   └── index.js               # React main page
│   ├── package.json
│   └── package-lock.json
│
└── README.md

⚙️ Setup Instructions
🔧 Backend (Flask API)
cd backend
python -m venv venv
venv\Scripts\activate        # On Windows
# OR
source venv/bin/activate     # On Mac/Linux

pip install -r requirements.txt
python app.py


Your backend will run at:
👉 http://127.0.0.1:5000

💻 Frontend (React)
cd frontend
npm install
npm start


The frontend will run at:
👉 http://localhost:3000

Make sure both the backend and frontend are running together.

🧾 Example API Test (via Postman or curl)

POST http://127.0.0.1:5000/predict

{
  "headline": "NASA announces successful launch of the James Webb Space Telescope."
}


✅ Example Response:

{
  "headline": "NASA announces successful launch of the James Webb Space Telescope.",
  "prediction": "Real",
  "confidence": 0.982
}

🧩 Technologies Used

Python 3.10+

Flask

Transformers (Hugging Face)

PyTorch

React.js

Pandas, scikit-learn

LIME (optional for explainability)

🔮 Future Work

Integrate Explainable AI (XAI) visualizations (e.g., LIME, SHAP)

Add Multilingual model support (for Hindi, Spanish, etc.)

Deploy on AWS / Hugging Face Spaces / Render / Vercel

Expand dataset to include social media news

👩‍💻 Author

Sakshi Jain [@its-sakshi]
🎓 Built with ❤️ using Python, Transformers, and React.
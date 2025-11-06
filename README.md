    # LIME-based Fake News Detector (Toy Project)

    ## What you get
    - A **Flask backend** (`backend/`) with:
      - `train_model.py` - toy training script (uses the small sample CSV provided).
      - `app.py` - Flask API exposing `/predict`.
      - `data/fake_or_real_news_small.csv` - small sample dataset (toy).
      - `requirements.txt` - Python dependencies.

    - A **Next.js frontend** (`frontend/`) with a minimal UI to call the backend.

    ## Quickstart (local)
    1. Create a Python virtual environment and install backend deps:
       ```bash
       cd backend
       python -m venv venv
       source venv/bin/activate   # on Windows use `venv\Scripts\activate`
       pip install -r requirements.txt
       ```

    2. Train the model (small toy dataset):
       ```bash
       python train_model.py
       ```
       This will produce `fake_news_model.pkl` and `vectorizer.pkl` in `backend/`.

    3. Run the Flask API:
       ```bash
       python app.py
       ```
       Backend will be available at `http://127.0.0.1:5000`.

    4. Start the frontend (in a separate terminal):
       ```bash
       cd frontend
       npm install
       npm run dev
       ```
       Open `http://localhost:3000`.

    ## Notes & next steps
    - The included dataset is a small toy CSV for quick testing. To train on a full Kaggle dataset:
      - Download a larger fake-news CSV from Kaggle (e.g. `https://www.kaggle.com/c/fake-news/data` or other public datasets).
      - Replace `backend/data/fake_or_real_news_small.csv` with the full CSV and adjust `train_model.py` column names if needed.
    - To improve accuracy, consider using transformer models (BERT) with the `transformers` library.
    - LIME works with any black-box model; for large transformer models you can still use LIME but consider runtime.

    ## Files structure
    [
  "backend/train_model.py",
  "backend/app.py",
  "backend/requirements.txt",
  "backend/data/fake_or_real_news_small.csv",
  "frontend/package.json",
  "frontend/pages/index.js"
]

    -- End of README

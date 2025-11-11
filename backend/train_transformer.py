import pandas as pd
from sklearn.model_selection import train_test_split
from transformers import DistilBertTokenizerFast, DistilBertForSequenceClassification, Trainer, TrainingArguments
import torch
from sklearn.utils import resample
import warnings
warnings.filterwarnings("ignore", category=pd.errors.DtypeWarning)

# 1. Load Kaggle dataset

fake_df = pd.read_csv("_local_backup/Fake.csv", low_memory=False)
true_df = pd.read_csv("_local_backup/True.csv", low_memory=False)

fake_df["label"] = 0
true_df["label"] = 1
min_len = min(len(fake_df), len(true_df))
fake_df = fake_df.sample(min_len)
true_df = true_df.sample(min_len)

df = pd.concat([fake_df, true_df]).sample(frac=1).reset_index(drop=True)
df = pd.concat([fake_df, true_df]).sample(frac=1, random_state=42).reset_index(drop=True)
texts = df["text"].tolist()
labels = df["label"].tolist()

# 2. Split data
train_texts, val_texts, train_labels, val_labels = train_test_split(
    texts, labels, test_size=0.2, random_state=42
)

# 3. Tokenize
tokenizer = DistilBertTokenizerFast.from_pretrained("distilbert-base-uncased")
train_encodings = tokenizer(train_texts, truncation=True, padding=True, max_length=256)
val_encodings = tokenizer(val_texts, truncation=True, padding=True, max_length=256)

# 4. Convert to torch Dataset
class NewsDataset(torch.utils.data.Dataset):
    def __init__(self, encodings, labels):
        self.encodings = encodings
        self.labels = labels
    def __len__(self):
        return len(self.labels)
    def __getitem__(self, idx):
        item = {key: torch.tensor(val[idx]) for key, val in self.encodings.items()}
        item["labels"] = torch.tensor(self.labels[idx])
        return item

train_dataset = NewsDataset(train_encodings, train_labels)
val_dataset = NewsDataset(val_encodings, val_labels)

# 5. Load pre-trained model and fine-tune
model = DistilBertForSequenceClassification.from_pretrained("distilbert-base-uncased", num_labels=2)

training_args = TrainingArguments(
    output_dir="./results",
    per_device_train_batch_size=8,
    per_device_eval_batch_size=8,
    num_train_epochs=2,
    eval_strategy="steps",
    save_strategy="steps",  # ✅ match eval_strategy
    logging_dir="./logs",
    logging_steps=100,
    learning_rate=2e-5,
    load_best_model_at_end=True,
    report_to="none"
)


trainer = Trainer(
    model=model,
    args=training_args,
   train_dataset=train_dataset,
   eval_dataset=val_dataset,
   processing_class=tokenizer,
)

trainer.train()

# 6. Save model and tokenizer
import os

# 6. Save model and tokenizer
# ✅ Create backend folder paths safely, even if they don’t exist yet
save_dir_model = os.path.join(os.getcwd(), "backend", "fake_news_model_transformer")
save_dir_tokenizer = os.path.join(os.getcwd(), "backend", "vectorizer_transformer")

os.makedirs(save_dir_model, exist_ok=True)
os.makedirs(save_dir_tokenizer, exist_ok=True)

# ✅ Save model and tokenizer
model.save_pretrained(save_dir_model)
tokenizer.save_pretrained(save_dir_tokenizer)

print("✅ Transformer model trained and saved successfully at:")
print("Model directory:", save_dir_model)
print("Tokenizer directory:", save_dir_tokenizer)

# model.save_pretrained("backend/fake_news_model_transformer")
# tokenizer.save_pretrained("backend/vectorizer_transformer")

# print("✅ Transformer model trained and saved successfully!")
# import pandas as pd
# import torch
# from torch.utils.data import Dataset, DataLoader
# from transformers import DistilBertTokenizerFast, DistilBertForSequenceClassification, Trainer, TrainingArguments
# from sklearn.model_selection import train_test_split
# from sklearn.metrics import accuracy_score, precision_recall_fscore_support
# import os

# # ✅ Paths
# TRUE_PATH = "data/True.csv"
# FAKE_PATH = "data/Fake.csv"
# MODEL_DIR = "models/distilbert_model"

# # ✅ Load and prepare dataset
# true_df = pd.read_csv(TRUE_PATH)
# fake_df = pd.read_csv(FAKE_PATH)

# true_df["label"] = 1
# fake_df["label"] = 0

# data = pd.concat([true_df, fake_df]).sample(frac=1, random_state=42).reset_index(drop=True)
# texts = data["text"].astype(str).tolist()
# labels = data["label"].tolist()

# train_texts, val_texts, train_labels, val_labels = train_test_split(texts, labels, test_size=0.2, random_state=42)

# # ✅ Tokenizer
# tokenizer = DistilBertTokenizerFast.from_pretrained("distilbert-base-uncased")

# class NewsDataset(Dataset):
#     def __init__(self, texts, labels, tokenizer, max_len=512):
#         self.encodings = tokenizer(texts, truncation=True, padding=True, max_length=max_len)
#         self.labels = labels

#     def __getitem__(self, idx):
#         item = {key: torch.tensor(val[idx]) for key, val in self.encodings.items()}
#         item["labels"] = torch.tensor(self.labels[idx])
#         return item

#     def __len__(self):
#         return len(self.labels)

# train_dataset = NewsDataset(train_texts, train_labels, tokenizer)
# val_dataset = NewsDataset(val_texts, val_labels, tokenizer)

# # ✅ Model
# model = DistilBertForSequenceClassification.from_pretrained("distilbert-base-uncased", num_labels=2)

# # ✅ Metrics
# def compute_metrics(pred):
#     labels = pred.label_ids
#     preds = pred.predictions.argmax(-1)
#     precision, recall, f1, _ = precision_recall_fscore_support(labels, preds, average='binary')
#     acc = accuracy_score(labels, preds)
#     return {"accuracy": acc, "f1": f1, "precision": precision, "recall": recall}

# # ✅ Training setup
# training_args = TrainingArguments(
#     output_dir="./results",
#     evaluation_strategy="epoch",
#     save_strategy="epoch",
#     learning_rate=2e-5,
#     per_device_train_batch_size=8,
#     per_device_eval_batch_size=8,
#     num_train_epochs=3,
#     weight_decay=0.01,
# )

# trainer = Trainer(
#     model=model,
#     args=training_args,
#     train_dataset=train_dataset,
#     eval_dataset=val_dataset,
#     compute_metrics=compute_metrics,
# )

# # ✅ Train model
# trainer.train()

# # ✅ Save model & tokenizer
# os.makedirs(MODEL_DIR, exist_ok=True)
# model.save_pretrained(MODEL_DIR)
# tokenizer.save_pretrained(MODEL_DIR)

# print(f"✅ Model saved to {MODEL_DIR}")

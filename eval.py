import numpy as np
import torch
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from sklearn.metrics import accuracy_score, f1_score

MODEL_DIR = "camembert-allocine-sentiment"
DATA_FILES = {"test": "test-00000-of-00001.parquet"}

def main():
    ds = load_dataset("parquet", data_files=DATA_FILES)["test"]
    texts = ds["review"]
    y_true = np.array(ds["label"])

    tok = AutoTokenizer.from_pretrained(MODEL_DIR)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    model.eval()

    bs = 64
    preds = []
    for i in range(0, len(texts), bs):
        batch = texts[i:i+bs]
        inputs = tok(batch, return_tensors="pt", truncation=True, padding=True, max_length=256).to(device)
        with torch.no_grad():
            logits = model(**inputs).logits
        preds.append(torch.argmax(logits, dim=-1).cpu().numpy())

    y_pred = np.concatenate(preds)

    print("=== TEST EVAL (recomputed) ===")
    print({
        "test_accuracy": float(accuracy_score(y_true, y_pred)),
        "test_f1": float(f1_score(y_true, y_pred, average="binary")),
    })

if __name__ == "__main__":
    main()

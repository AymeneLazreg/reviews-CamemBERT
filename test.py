import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

MODEL_DIR = "camembert-allocine-sentiment"

tok = AutoTokenizer.from_pretrained(MODEL_DIR)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR)

device = "cuda" if torch.cuda.is_available() else "cpu"
model.to(device)
model.eval()

text = input("Commentaire: ").strip()

inputs = tok(text, return_tensors="pt", truncation=True, padding=True, max_length=256).to(device)

with torch.no_grad():
    logits = model(**inputs).logits

proba = torch.softmax(logits, dim=-1)[0].detach().cpu().numpy()

pred = int(proba.argmax())  # 0=neg, 1=pos
label = "positif" if pred == 1 else "negatif"

print("\nRésultat:", label)
print(f"Probas -> negatif: {proba[0]:.4f} | positif: {proba[1]:.4f}")

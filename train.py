import os
import numpy as np
import torch
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForSequenceClassification, TrainingArguments, Trainer
from sklearn.metrics import accuracy_score, f1_score

def main():
    print("Torch:", torch.__version__)
    print("CUDA available:", torch.cuda.is_available())
    if torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0))
        print("CUDA runtime:", torch.version.cuda)
    print("Using device:", "cuda" if torch.cuda.is_available() else "cpu")
    print("-" * 60)

    # Load local parquet splits
    data_files = {
        "train": "train-00000-of-00001.parquet",
        "validation": "validation-00000-of-00001.parquet",
        "test": "test-00000-of-00001.parquet",
    }
    ds = load_dataset("parquet", data_files=data_files)

    # Tokenizer
    model_ckpt = "almanach/camembert-base"
    tokenizer = AutoTokenizer.from_pretrained(model_ckpt)

    max_len = 256  # si OOM -> 128
    def tokenize(batch):
        return tokenizer(batch["review"], truncation=True, padding="max_length", max_length=max_len)

    ds_tok = ds.map(tokenize, batched=True, desc="Tokenizing")
    ds_tok = ds_tok.remove_columns(["review"])
    ds_tok = ds_tok.rename_column("label", "labels")
    ds_tok.set_format("torch")
    
    print("train rows:", len(ds_tok["train"]))
    print("val rows:", len(ds_tok["validation"]))
    print("test rows:", len(ds_tok["test"]))


    # Model
    model = AutoModelForSequenceClassification.from_pretrained(model_ckpt, num_labels=2)

    # Metrics (sans evaluate)
    def compute_metrics(eval_pred):
        logits, labels = eval_pred
        preds = np.argmax(logits, axis=-1)
        return {
            "accuracy": accuracy_score(labels, preds),
            "f1": f1_score(labels, preds, average="binary"),
        }

    # Training args (Transformers >= 4.57)
    args = TrainingArguments(
        output_dir="camembert-allocine-runs",
        eval_strategy="epoch",      # <-- IMPORTANT (au lieu de evaluation_strategy)
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        greater_is_better=True,

        learning_rate=2e-5,
        weight_decay=0.01,
        num_train_epochs=3,

        per_device_train_batch_size=16,
        per_device_eval_batch_size=32,

        fp16=torch.cuda.is_available(),  # RTX 3060 => True
        report_to="none",
        logging_steps=200,
        save_total_limit=2,
        seed=42,
    )

    trainer = Trainer(
    model=model,
    args=args,
    train_dataset=ds_tok["train"],
    eval_dataset=ds_tok["validation"],
    processing_class=tokenizer,
    compute_metrics=compute_metrics,
)


    trainer.train()

    print("\n=== TEST EVAL ===")
    test_metrics = trainer.evaluate(ds_tok["test"])
    print(test_metrics)

    out_dir = "camembert-allocine-sentiment"
    os.makedirs(out_dir, exist_ok=True)
    trainer.save_model(out_dir)
    tokenizer.save_pretrained(out_dir)
    print(f"\nSaved to: {out_dir}/")

if __name__ == "__main__":
    main()

import mlflow
import mlflow.pytorch
import torch
import numpy as np
from datasets import load_dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
    DataCollatorWithPadding,
)
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from src.core.config import settings
from src.core.logging import logger

def compute_metrics(eval_pred):
    logits, labels = eval_pred
    predictions = np.argmax(logits, axis=-1)
    precision, recall, f1, _ = precision_recall_fscore_support(labels, predictions, average='binary')
    acc = accuracy_score(labels, predictions)
    return {
        'accuracy': acc,
        'f1': f1,
        'precision': precision,
        'recall': recall
    }

def train_model():
    # Set up MLflow
    mlflow.set_tracking_uri(settings.MLFLOW_TRACKING_URI)
    mlflow.set_experiment(settings.MLFLOW_EXPERIMENT_NAME)

    logger.info("Loading dataset...")
    # Using a small subset for demonstration
    dataset = load_dataset("imdb")
    train_dataset = dataset["train"].shuffle(seed=42).select(range(1000))  # Small sample
    test_dataset = dataset["test"].shuffle(seed=42).select(range(200))    # Small sample

    logger.info(f"Loading tokenizer and model: {settings.BASE_MODEL}")
    tokenizer = AutoTokenizer.from_pretrained(settings.BASE_MODEL)
    model = AutoModelForSequenceClassification.from_pretrained(settings.BASE_MODEL, num_labels=2)

    def tokenize_function(examples):
        return tokenizer(examples["text"], padding="max_length", truncation=True, max_length=settings.MAX_LENGTH)

    logger.info("Tokenizing datasets...")
    tokenized_train = train_dataset.map(tokenize_function, batched=True)
    tokenized_test = test_dataset.map(tokenize_function, batched=True)

    data_collator = DataCollatorWithPadding(tokenizer=tokenizer)

    training_args = TrainingArguments(
        output_dir="./results",
        learning_rate=settings.LEARNING_RATE,
        per_device_train_batch_size=settings.BATCH_SIZE,
        per_device_eval_batch_size=settings.BATCH_SIZE,
        num_train_epochs=settings.EPOCHS,
        weight_decay=0.01,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        logging_dir="./logs",
        report_to="none",  # We'll use MLflow manually
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_train,
        eval_dataset=tokenized_test,
        processing_class=tokenizer,
        data_collator=data_collator,
        compute_metrics=compute_metrics,
    )

    with mlflow.start_run() as run:
        logger.info("Starting training...")
        # Log parameters
        mlflow.log_params({
            "base_model": settings.BASE_MODEL,
            "learning_rate": settings.LEARNING_RATE,
            "batch_size": settings.BATCH_SIZE,
            "epochs": settings.EPOCHS,
            "max_length": settings.MAX_LENGTH
        })

        trainer.train()

        logger.info("Evaluating model...")
        eval_results = trainer.evaluate()
        
        # Log metrics
        mlflow.log_metrics({
            "eval_loss": eval_results["eval_loss"],
            "eval_accuracy": eval_results["eval_accuracy"],
            "eval_f1": eval_results["eval_f1"],
            "eval_precision": eval_results["eval_precision"],
            "eval_recall": eval_results["eval_recall"]
        })

        # Save model and tokenizer
        logger.info("Saving model and tokenizer...")
        model_path = settings.MODEL_DIR / settings.MODEL_NAME
        model.save_pretrained(model_path)
        tokenizer.save_pretrained(model_path)

        # Log model to MLflow registry
        mlflow.pytorch.log_model(
            pytorch_model=model,
            artifact_path="model",
            registered_model_name=settings.MODEL_NAME
        )
        
        logger.info(f"Run ID: {run.info.run_id}")
        logger.info(f"Model saved to {model_path} and logged to MLflow.")

if __name__ == "__main__":
    train_model()

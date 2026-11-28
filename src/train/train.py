import mlflow
import mlflow.pytorch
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
from src.core.config import (
    MLFLOW_TRACKING_URI,
    MLFLOW_EXPERIMENT_NAME,
    BASE_MODEL,
    MODEL_NAME,
    MODEL_DIR,
    BATCH_SIZE,
    LEARNING_RATE,
    EPOCHS,
    MAX_LENGTH,
)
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
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(MLFLOW_EXPERIMENT_NAME)

    logger.info("Loading dataset...")
    dataset = load_dataset("stanfordnlp/imdb")
    train_dataset = dataset["train"].shuffle(seed=42).select(range(5000))
    test_dataset = dataset["test"].shuffle(seed=42).select(range(1000))

    logger.info(f"Loading tokenizer and model: {BASE_MODEL}")
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    model = AutoModelForSequenceClassification.from_pretrained(BASE_MODEL, num_labels=2)

    def tokenize_function(examples):
        return tokenizer(examples["text"], padding="max_length", truncation=True, max_length=MAX_LENGTH)

    logger.info("Tokenizing datasets...")
    tokenized_train = train_dataset.map(tokenize_function, batched=True)
    tokenized_test = test_dataset.map(tokenize_function, batched=True)

    data_collator = DataCollatorWithPadding(tokenizer=tokenizer)

    training_args = TrainingArguments(
        output_dir="./results",
        learning_rate=LEARNING_RATE,
        per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size=BATCH_SIZE,
        num_train_epochs=EPOCHS,
        weight_decay=0.01,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        report_to="none",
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
        mlflow.log_params({
            "base_model": BASE_MODEL,
            "learning_rate": LEARNING_RATE,
            "batch_size": BATCH_SIZE,
            "epochs": EPOCHS,
            "max_length": MAX_LENGTH
        })

        trainer.train()

        logger.info("Evaluating model...")
        eval_results = trainer.evaluate()

        mlflow.log_metrics({
            "eval_loss": eval_results["eval_loss"],
            "eval_accuracy": eval_results["eval_accuracy"],
            "eval_f1": eval_results["eval_f1"],
            "eval_precision": eval_results["eval_precision"],
            "eval_recall": eval_results["eval_recall"]
        })

        logger.info("Saving model and tokenizer...")
        model_path = MODEL_DIR / MODEL_NAME
        model.save_pretrained(model_path)
        tokenizer.save_pretrained(model_path)

        mlflow.pytorch.log_model(
            pytorch_model=model,
            artifact_path="model",
            registered_model_name=MODEL_NAME,
            serialization_format="pickle"
        )

        logger.info(f"Run ID: {run.info.run_id}")
        logger.info(f"Model saved to {model_path} and logged to MLflow.")


if __name__ == "__main__":
    train_model()

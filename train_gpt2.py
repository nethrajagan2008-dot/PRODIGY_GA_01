from pathlib import Path
import shutil
from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    DataCollatorForLanguageModeling,
    Trainer,
    TrainingArguments,
)

MODEL_NAME = "gpt2"
DATA_PATH = "data/dataset.txt"
OUTPUT_DIR = "./gpt2-finetuned"
BLOCK_SIZE = 128


def main():
    if not Path(DATA_PATH).exists():
        raise FileNotFoundError(f"Missing {DATA_PATH}. Add training text first.")

    shutil.rmtree(OUTPUT_DIR, ignore_errors=True)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    tokenizer.pad_token = tokenizer.eos_token

    raw_datasets = load_dataset("text", data_files={"train": DATA_PATH})

    def tokenize_fn(batch):
        return tokenizer(batch["text"], truncation=True, max_length=BLOCK_SIZE)

    tokenized = raw_datasets.map(
        tokenize_fn,
        batched=True,
        remove_columns=["text"],
    )

    data_collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)
    model = AutoModelForCausalLM.from_pretrained(MODEL_NAME)

    training_args = TrainingArguments(
        output_dir=OUTPUT_DIR,
        num_train_epochs=3,
        per_device_train_batch_size=2,
        save_steps=200,
        save_total_limit=2,
        logging_steps=25,
        learning_rate=5e-5,
        warmup_steps=20,
        report_to="none",
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized["train"],
        data_collator=data_collator,
    )

    trainer.train()
    trainer.save_model(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)
    print(f"Saved fine-tuned model to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
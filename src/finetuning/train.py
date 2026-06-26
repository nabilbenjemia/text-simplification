import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    TrainingArguments,
    Trainer
)
from peft import LoraConfig, get_peft_model
from datasets import Dataset

import config
from data import load_data
from dataset_builder import tokenize_function

import logging
import time

def main():
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        handlers=[
            logging.FileHandler("train.log"),
            logging.StreamHandler()
        ]
    )

    logger = logging.getLogger(__name__)
    logger.info("Starting training script...")
    logger.info(f"Using model: {config.MODEL_NAME}")
    logger.info(f"Learning rate: {config.LR}")
    logger.info(f"Batch size: {config.BATCH_SIZE}")
    logger.info(f"Gradient accumulation steps: {config.GRAD_ACCUM}")
    logger.info(f"Max sequence length: {config.MAX_LENGTH}")
    logger.info(f"Using bf16: {config.USE_BF16}")
    logger.info(f"Epochs: {config.EPOCHS}")
    logger.info(f"Output directory: {config.OUTPUT_DIR}")

    # =========================
    # TOKENIZER
    # =========================
    tokenizer = AutoTokenizer.from_pretrained(config.MODEL_NAME, use_fast=True)
    tokenizer.pad_token = tokenizer.eos_token

    logger.info("Tokenization completed")
    
    # =========================
    # LOAD DATA
    # =========================
    logger.info("Loading datasets...")
    
    train_df = load_data(config.TRAIN_PATH)
    val_df = load_data(config.VAL_PATH)
    test_df = load_data(config.TEST_PATH)
    
    logger.info(f"Train size: {len(train_df)}")
    logger.info(f"Val size: {len(val_df)}")
    logger.info(f"Test size: {len(test_df)}")

    train_dataset = Dataset.from_dict({
    "source": train_df["source"].astype(str).tolist(),
    "target": train_df["target"].astype(str).tolist()
    }).map(lambda x: tokenize_function(x, tokenizer),
    remove_columns=["source", "target"])

    val_dataset = Dataset.from_dict({
        "source": val_df["source"].astype(str).tolist(),
        "target": val_df["target"].astype(str).tolist()
    }).map(lambda x: tokenize_function(x, tokenizer),
    remove_columns=["source", "target"])

    test_dataset = Dataset.from_dict({
        "source": test_df["source"].astype(str).tolist(),
        "target": test_df["target"].astype(str).tolist()
    }).map(lambda x: tokenize_function(x, tokenizer),
    remove_columns=["source", "target"])
    

    logger.info(f"Sample input_ids length: {len(train_dataset[0]['input_ids'])}")
    # =========================
    # MODEL
    # =========================
    model = AutoModelForCausalLM.from_pretrained(
        config.MODEL_NAME,
        device_map="auto",
        torch_dtype=torch.bfloat16 if config.USE_BF16 else torch.float16
    )
    logger.info("Loading model completed")

    # =========================
    # LORA
    # =========================
    lora_config = LoraConfig(
        r=8,
        lora_alpha=16,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"]
    )

    model = get_peft_model(model, lora_config)
    logger.info("LoRA applied successfully")
    logger.info("Trainable parameters after LoRA:")
    logger.info(model.print_trainable_parameters())

    # =========================
    # TRAINING ARGS
    # =========================
    training_args = TrainingArguments(
        output_dir=config.OUTPUT_DIR,

        per_device_train_batch_size=config.BATCH_SIZE,
        per_device_eval_batch_size=config.BATCH_SIZE,
        gradient_accumulation_steps=config.GRAD_ACCUM,

        learning_rate=config.LR,
        num_train_epochs=config.EPOCHS,

        logging_steps=config.LOGGING_STEPS,
        save_steps=config.SAVE_STEPS,
        eval_steps=config.EVAL_STEPS,

        eval_strategy="steps",
        save_strategy="steps",

        bf16=config.USE_BF16,
        fp16=not config.USE_BF16,

        dataloader_num_workers=config.DATALOADER_WORKERS,
        report_to="none",
        save_total_limit=config.SAVE_TOTAL_LIMIT,
        
        disable_tqdm=True
    )

    # =========================
    # TRAINER
    # =========================
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset
    )

    # =========================
    # TRAIN
    # =========================
    logger.info("Starting training...")
    start_time = time.time()
    trainer.train()
    end_time = time.time()
    logger.info(f"✅ Training completed in {end_time - start_time:.2f} seconds")

    # =========================
    # SAVE
    # =========================
    trainer.save_model(config.OUTPUT_DIR)
    tokenizer.save_pretrained(config.OUTPUT_DIR)


if __name__ == "__main__":
    main()
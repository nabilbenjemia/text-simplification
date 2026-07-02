import torch
import time
import logging

from torch.utils.data import DataLoader
from torch.optim import AdamW
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    get_scheduler
)
from peft import LoraConfig, get_peft_model

import config
from data import load_data
from dataset_builder import tokenize_function


# ==========================================================
# COLLATE FUNCTION (IMPORTANT FIX)
# ==========================================================
def collate_fn(batch):
    return {
        k: torch.tensor([item[k] for item in batch])
        for k in batch[0]
    }


# ==========================================================
# MAIN
# ==========================================================
def main():

    # =========================
    # OUTPUT DIR (runtime safe)
    # =========================
    config.OUTPUT_DIR = (
        f"./outputs/qwen3.5-lora-{config.EPOCHS}epoch-"
        f"LR{config.LR}-bs{config.BATCH_SIZE}-"
        f"gradacc{config.GRAD_ACCUM_STEPS}-"
        f"maxlen{config.MAX_LENGTH}-"
        f"r{config.LORA_R}-alpha{config.LORA_ALPHA}-dropout{config.LORA_DROPOUT}"
    )

    # =========================
    # LOGGING
    # =========================
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        handlers=[
            logging.FileHandler("train.log"),
            logging.StreamHandler()
        ]
    )

    logger = logging.getLogger(__name__)

    logger.info("Starting manual training script...")
    logger.info(f"Model: {config.MODEL_NAME}")
    logger.info(f"LR: {config.LR}")
    logger.info(f"Batch size: {config.BATCH_SIZE}")
    logger.info(f"Gradient accumulation steps: {config.GRAD_ACCUM_STEPS}")
    logger.info(f"Epochs: {config.EPOCHS}")
    logger.info(f"Max length: {config.MAX_LENGTH}")
    logger.info(f"BF16: {config.USE_BF16}")
    logger.info(f"LoRA R: {config.LORA_R}")
    logger.info(f"LoRA Alpha: {config.LORA_ALPHA}")
    logger.info(f"LoRA Dropout: {config.LORA_DROPOUT}")

    # =========================
    # DEVICE
    # =========================
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # =========================
    # TOKENIZER
    # =========================
    tokenizer = AutoTokenizer.from_pretrained(config.MODEL_NAME, use_fast=True)
    tokenizer.pad_token = tokenizer.eos_token

    logger.info("Tokenizer loaded")

    # =========================
    # DATA
    # =========================
    logger.info("Loading data...")

    train_df = load_data(config.TRAIN_PATH)
    val_df = load_data(config.VAL_PATH)

    logger.info(f"Train size: {len(train_df)}")
    logger.info(f"Val size: {len(val_df)}")

    train_dataset = [
        tokenize_function(
            {"source": s, "target": t},
            tokenizer,
            max_length=config.MAX_LENGTH
        )
        for s, t in zip(train_df["source"], train_df["target"])
    ]

    val_dataset = [
        tokenize_function(
            {"source": s, "target": t},
            tokenizer,
            max_length=config.MAX_LENGTH
        )
        for s, t in zip(val_df["source"], val_df["target"])
    ]

    # =========================
    # DATALOADERS
    # =========================
    train_loader = DataLoader(
        train_dataset,
        batch_size=config.BATCH_SIZE,
        shuffle=True,
        num_workers=config.DATALOADER_WORKERS,
        collate_fn=collate_fn
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=config.BATCH_SIZE,
        shuffle=False,
        num_workers=config.DATALOADER_WORKERS,
        collate_fn=collate_fn
    )

    logger.info("DataLoaders ready")

    # =========================
    # MODEL
    # =========================
    model = AutoModelForCausalLM.from_pretrained(
        config.MODEL_NAME,
        torch_dtype=torch.bfloat16 if config.USE_BF16 else torch.float16
    )

    logger.info("Model loaded")

    # =========================
    # LORA
    # =========================
    lora_config = LoraConfig(
        r=config.LORA_R,
        lora_alpha=config.LORA_ALPHA,
        lora_dropout=config.LORA_DROPOUT,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=config.LORA_TARGET_MODULES
    )

    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    model.to(device)

    # =========================
    # OPTIMIZER
    # =========================
    optimizer = AdamW(model.parameters(), lr=config.LR)

    # =========================
    # SCHEDULER
    # =========================
    total_steps = len(train_loader) * config.EPOCHS

    scheduler = get_scheduler(
        name=config.SCHEDULER_TYPE,
        optimizer=optimizer,
        num_warmup_steps=int(config.WARMUP_RATIO * total_steps),
        num_training_steps=total_steps
    )

    # =========================
    # TRAINING LOOP
    # =========================
    logger.info("Starting training...")

    global_step = 0
    start_time = time.time()

    for epoch in range(config.EPOCHS):

        model.train()
        epoch_loss = 0

        logger.info(f"Epoch {epoch+1}/{config.EPOCHS}")

        for step, batch in enumerate(train_loader):

            # move batch to device (FIXED)
            batch = {k: v.to(device) for k, v in batch.items()}

            outputs = model(
                input_ids=batch["input_ids"],
                attention_mask=batch["attention_mask"],
                labels=batch["labels"]
            )

            loss = outputs.loss
            loss.backward()

            # gradient clipping
            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                config.MAX_GRAD_NORM
            )

            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()

            epoch_loss += loss.item()
            global_step += 1

            if global_step % config.LOGGING_STEPS == 0:
                logger.info(f"Step {global_step} | Loss: {loss.item():.4f}")

        avg_loss = epoch_loss / len(train_loader)
        logger.info(f"Epoch {epoch+1} training loss: {avg_loss:.4f}")

        # =========================
        # VALIDATION
        # =========================
        model.eval()
        val_loss = 0

        with torch.no_grad():
            for batch in val_loader:

                batch = {k: v.to(device) for k, v in batch.items()}

                outputs = model(
                    input_ids=batch["input_ids"],
                    attention_mask=batch["attention_mask"],
                    labels=batch["labels"]
                )

                val_loss += outputs.loss.item()

        val_loss /= len(val_loader)
        logger.info(f"Epoch {epoch+1} validation loss: {val_loss:.4f}")

    end_time = time.time()

    logger.info(f"Training finished in {(end_time - start_time)/60:.2f} minutes")

    # =========================
    # SAVE MODEL
    # =========================
    model.save_pretrained(config.OUTPUT_DIR)
    tokenizer.save_pretrained(config.OUTPUT_DIR)

    logger.info(f"Model saved to {config.OUTPUT_DIR}")


# ==========================================================
if __name__ == "__main__":
    main()
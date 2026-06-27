import torch
import re

def simplify(text, tokenizer, model, model_type):

    device = next(model.parameters()).device

    # ==========================================================
    # Seq2Seq models (T5, FLAN-T5, ...)
    # ==========================================================
    if model_type == "seq2seq":

        prompt = f"Simplify the following biomedical sentence:\n\n{text}"

        inputs = tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=tokenizer.model_max_length,
        ).to(device)

        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=128,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )

        return tokenizer.decode(
            outputs[0],
            skip_special_tokens=True,
        ).strip()

    # ==========================================================
    # Causal models (Qwen, Llama, Mistral...)
    # ==========================================================
    else:

        messages = [
            {
                "role": "system",
                "content": (
                    "You are a biomedical text simplification assistant. "
                    "Rewrite the user's sentence in plain language while "
                    "preserving its meaning. Return ONLY the simplified sentence."
                ),
            },
            {
                "role": "user",
                "content": text,
            },
        ]

        prompt = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,   # Official Qwen3.5 option
        )

        inputs = tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
        ).to(device)

        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=128,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )

        generated_ids = outputs[0][inputs.input_ids.shape[1]:]

        prediction = tokenizer.decode(
            generated_ids,
            skip_special_tokens=True,
        ).strip()

        return prediction
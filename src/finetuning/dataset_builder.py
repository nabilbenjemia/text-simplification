from transformers import AutoTokenizer

model_name = "Qwen/Qwen3.5-2B"

def build_messages(text):
    return [
        {
            "role": "system",
            "content": (
                "You are a biomedical text simplification assistant. "
                "Rewrite the sentence in plain language while preserving meaning."
            ),
        },
        {
            "role": "user",
            "content": text,
        },
    ]


def tokenize_function(example, tokenizer, max_length=512):

    messages = build_messages(example["source"])

    prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True
    )

    full_text = prompt + example["target"] + tokenizer.eos_token

    tokenized = tokenizer(
        full_text,
        truncation=True,
        max_length=max_length,
        padding="max_length"
    )

    input_ids = tokenized["input_ids"]
    attention_mask = tokenized["attention_mask"]

    labels = input_ids.copy()

    prompt_ids = tokenizer(
        prompt,
        add_special_tokens=False,
        truncation=True,
        max_length=max_length
    )["input_ids"]

    prompt_len = len(prompt_ids)

    # mask prompt (no loss on instruction)
    labels[:prompt_len] = [-100] * prompt_len

    # mask padding
    labels = [
        t if t != tokenizer.pad_token_id else -100
        for t in labels
    ]

    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels
    }
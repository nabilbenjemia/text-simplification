from transformers import AutoTokenizer

model_name = "Qwen/Qwen3.5-2B"

def format_example(complex_text, simple_text):
    return  f"""<|im_start|>user
            Simplify this scientific sentence:
            {complex_text}
            <|im_end|>
            <|im_start|>assistant
            {simple_text}
            <|im_end|>"""


def tokenize_function(example, tokenizer, max_length=512):
    text = format_example(example["source"], example["target"])

    # split manually
    user_part, assistant_part = text.split("<|im_start|>assistant")

    full = tokenizer(
        text,
        truncation=True,
        max_length=max_length,
        padding="max_length"
    )

    labels = full["input_ids"].copy()

    user_tokens = tokenizer(
        user_part,
        add_special_tokens=False
    )["input_ids"]

    # mask user part
    labels[:len(user_tokens)] = [-100] * len(user_tokens)

    # mask padding
    labels = [
        t if t != tokenizer.pad_token_id else -100
        for t in labels
    ]

    return {
        "input_ids": full["input_ids"],
        "attention_mask": full["attention_mask"],
        "labels": labels
    }
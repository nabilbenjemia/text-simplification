from transformers import AutoTokenizer

model_name = "Qwen/Qwen3.5-2B"
tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)


def format_example(complex_text, simple_text):
    return  f"""<|im_start|>user
            Simplify this scientific sentence:
            {complex_text}
            <|im_end|>
            <|im_start|>assistant
            {simple_text}
            <|im_end|>"""


def tokenize_function(example, max_length=512):
    text = format_example(
        example["source"],
        example["target"]
    )

    tokens = tokenizer(
        text,
        truncation=True,
        max_length=max_length,
        padding="max_length"
    )

    input_ids = tokens["input_ids"]

    # labels = copy input_ids
    labels = input_ids.copy()

    # mask padding
    labels = [
        token if token != tokenizer.pad_token_id else -100
        for token in labels
    ]

    assistant_marker = tokenizer.encode(
        "<|im_start|>assistant",
        add_special_tokens=False
    )

    def find_sublist(lst, sub):
        for i in range(len(lst) - len(sub) + 1):
            if lst[i:i+len(sub)] == sub:
                return i
        return -1

    assistant_start = find_sublist(input_ids, assistant_marker)

    if assistant_start != -1:
        labels[:assistant_start] = [-100] * assistant_start

    tokens["labels"] = labels

    return tokens
models = [
    # -------------------------
    # 🟢 Baselines
    # -------------------------
    {
        "name": "t5-small",
        "type": "seq2seq",
        "family": "t5"
    },
    {
        "name": "google/flan-t5-base",
        "type": "seq2seq",
        "family": "t5"
    },

    # -------------------------
    # 🟡 Task-specific fine-tune
    # -------------------------
    {
        "name": "mrm8488/t5-small-finetuned-text-simplification",
        "type": "seq2seq",
        "family": "t5"
    },

    # -------------------------
    # 🔵 Strong instruction LLM
    # -------------------------
    {
        "name": "Qwen/Qwen2.5-3B-Instruct",
        "type": "causal",
        "family": "qwen"
    },
    {
        "name": "Qwen/Qwen2.5-7B-Instruct",
        "type": "causal",
        "family": "qwen"
    },
    {
        "name": "Qwen/Qwen3.5-2B",
        "type": "causal",
        "family": "qwen"
    },

    # -------------------------
    # 🟣 Compact Phi model (optional strong baseline)
    # -------------------------
    {
        "name": "microsoft/Phi-3-mini-4k-instruct",
        "type": "causal",
        "family": "phi"
    },
    
    # -------------------------
    # 🟠 Additional strong LLMs (optional
    # -------------------------
    {
    "name": "razent/SciFive-base-Pubmed_PMC",
    "type": "seq2seq",
    "family": "scifive"
    },
    {
    "name": "google/pegasus-large",
    "type": "seq2seq",
    "family": "pegasus"
    },
    {
    "name": "google/gemma-2-2b-it",
    "type": "causal",
    "family": "gemma"
    },
    {
    "name": "mistralai/Mistral-7B-Instruct-v0.3",
    "type": "causal",
    "family": "mistral"
    },
    {
    "name": "HuggingFaceTB/SmolLM2-1.7B-Instruct",
    "type": "causal",
    "family": "smollm"
    },
    {
    "name": "Qwen/Qwen2.5-1.5B-Instruct",
    "type": "causal",
    "family": "qwen"
    },
    {
    "name": "google/flan-t5-small",
    "type": "seq2seq",
    "family": "t5"
    },
    {
    "name": "google/flan-t5-large",
    "type": "seq2seq",
    "family": "t5"
    },
    {
    "name": "google/flan-t5-xl",
    "type": "seq2seq",
    "family": "t5"
    },
    
    {
        "name": "Qwen/Qwen3-4B-Instruct-2507",
        "type": "causal",
        "family": "qwen"
    },
    {
        "name": "Qwen/Qwen3-30B-A3B-Instruct-2507",
        "type": "causal",
        "family": "qwen"
    },
    {
        "name": "Qwen/Qwen3-235B-A22B-Instruct-2507",
        "type": "causal",
        "family": "qwen"
    }
    
]
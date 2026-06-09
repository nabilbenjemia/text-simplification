import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM, AutoModelForCausalLM

def simplify(text, tokenizer, model, model_type):

    first_device = next(model.parameters()).device

    if model_type == "seq2seq":
        prompt = f"simplify this scientific text: {text}"
        inputs = tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True
        )

        inputs = {k: v.to(first_device) for k, v in inputs.items()}

        outputs = model.generate(
            **inputs,
            max_new_tokens=128,
            do_sample=False
        )

        return tokenizer.decode(
            outputs[0],
            skip_special_tokens=True
        )

    else:
        prompt = f"""
        You are a text simplification system.

        Task: Rewrite this scientific sentence and simplify it.

        Rules:
        - Output ONLY the simplified sentence
        - No labels
        - No prefixes
        - No explanations
        - No formatting
        - Do NOT explain
        - Do NOT add commentary
        - Do NOT repeat the instruction
        
        ---
        
        Example1:
        Input: One of the three studies included participants with 'neurodegenerative diseases', with MS people being a subset of the randomised population.
        Output: The third study (Ne-PAL) included participants with MS and other neurodegenerative diseases.
        
        Example2:
        Input: Resuscitation with a nasal interface in the DR, compared with a face mask, may have little to no effect on the incidence of air leaks (RR 1.09, 95% CI 0.85 to 1.09; 2 studies, 507 infants; low-certainty evidence), or the need for supplemental oxygen at 36 weeks' corrected gestational age (RR 1.06, 95% CI 0.8 to 1.40; 2 studies, 507 infants; low-certainty evidence).
        Output: Using a nasal interface may have little to no effect on the rate of lung complications (e.g. chronic lung disease, or air leaks).
        
        Example3:
        Input: Large RCTs with a double-blind, parallel-group design are required to determine the efficacy and tolerability of treatment for epilepsy in people with Alzheimer's disease.
        Output: Large randomized controlled trials are required to determine how effective and well tolerated treatments are for epilepsy in people with Alzheimer's disease.
        
        ----

        Now simplify:
        Input: {text}
        Output:
        """
        messages = [
            {"role": "user", "content": prompt}
        ]

        input_text = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True
        )

        inputs = tokenizer(
            input_text,
            return_tensors="pt"
        )

        inputs = {k: v.to(first_device) for k, v in inputs.items()}

        outputs = model.generate(
            **inputs,
            max_new_tokens=128,
            do_sample=False
        )
        
        generated_ids = outputs[0][inputs["input_ids"].shape[1]:]

        return tokenizer.decode(
            generated_ids,
            skip_special_tokens=True
        )

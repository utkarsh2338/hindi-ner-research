---
license: apache-2.0
base_model: Qwen/Qwen3.5-0.8B
library_name: peft
language: [hi]
datasets: [shukla14/naamapadam-hi-ner-json-cleaned, ai4bharat/naamapadam]
tags: [ner, hindi, lora, json, named-entity-recognition]
pipeline_tag: text-generation
---
# qwen3.5-0.8b-hindi-ner-lora

LoRA adapter for [Qwen/Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B) that extracts PER/ORG/LOC
entities from a Hindi sentence and answers with JSON: `{"entities":[{"text":"...","type":"PER"}]}`.

Code, data analysis and full report: https://github.com/<user>/hindi-ner-research

## Base model and architecture
Qwen/Qwen3.5-0.8B: Apache-2.0, 763,215,680 parameters in the text model
(hybrid Gated DeltaNet linear attention + full attention, 24 layers, hidden 1024, vocab 248,320, tied
embeddings). Only the language model is used.

## Fine-tuning
LoRA r=16, alpha=32, dropout=0.05, target modules: all-linear
(10,822,656 trainable parameters). Loss on answer tokens only.
lr 0.0002, cosine schedule, warmup 0.03, weight decay
0.01, 1 epoch, effective batch 32,
max length 512, seed 42, bf16 mixed precision.
Training data: `train_20k` of [shukla14/naamapadam-hi-ner-json-cleaned](https://huggingface.co/datasets/shukla14/naamapadam-hi-ner-json-cleaned).
Hardware: Tesla T4; training time 12437.4 s.
Checkpoint checkpoint-625 was selected on validation micro-F1 (70.24); the test set was
not used for selection.

## Evaluation (naamapadam hi test, 867 manually annotated sentences)
Exact text + type match, strict JSON policy (an invalid output counts as no predictions).

| system | P | R | F1 | PER F1 | ORG F1 | LOC F1 | invalid JSON % |
|---|---|---|---|---|---|---|---|
| fine-tuned (this adapter) | 74.61 | 77.71 | 76.13 | 79.03 | 68.94 | 78.88 | 0.58 |
| base model, 3-shot | 29.64 | 49.25 | 37.01 | 41.50 | 33.78 | 35.05 | 5.31 |

95% bootstrap CI for micro-F1 (1,000 sentence resamples): 73.57 - 78.52.

## Usage
```python
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
tok = AutoTokenizer.from_pretrained("Qwen/Qwen3.5-0.8B")  # the adapter repo holds no tokenizer
model = PeftModel.from_pretrained(AutoModelForCausalLM.from_pretrained("Qwen/Qwen3.5-0.8B"), "shukla14/qwen3.5-0.8b-hindi-ner-lora")
# build the prompt with src/utils/prompts.py from the GitHub repo (system prompt + user message),
# apply the chat template with enable_thinking=False and decode greedily.
```

## Intended use and limitations
Research on Hindi NER with small generative models. Trained on machine-projected labels, so it inherits
their conventions and errors (e.g. inconsistent treatment of titles, government bodies and adjectival
nationalities). Only PER/ORG/LOC. Not evaluated outside news-style Hindi. Outputs should be validated
with the JSON parser in the repository.

import json
from datasets import Dataset
from unsloth import FastLanguageModel
from transformers import TrainingArguments
from trl import SFTTrainer
import torch

with open('sample_real_estate_properties.json', 'r') as f:
    data = json.load(f)

    tuning_examples = []
    for item in data:
        tuning_examples.append(f"<|user|>{item['prompt']}<|assistant|>{json.dumps(item['response'])}<|endoftext|>")

dataset = Dataset.from_dict({"text": tuning_examples})

model, tokenizer = FastLanguageModel.from_pretrained(
    model_name="unsloth/llama-3-8b-Instruct-bnb-4bit",
    max_seq_len=2048,
    dtype=None,
    load_in_4bit=True,
    device_map="auto"
)

trainer = SFTTrainer(
    model=model,
    train_dataset=dataset,
    dataset_text_field="text",
    max_seq_length=2048,
    args=TrainingArguments(
        per_device_train_batch_size=2,
        gradient_accumulation_steps=4,
        warmup_steps=5,
        max_steps=60,
        learning_rate=2e-4,
        fp16=not torch.cuda.is_bf16_supported(),
        bf16=torch.cuda.is_bf16_supported(),
        logging_steps=1,
        optim="adamw_8bit",
        weight_decay=0.01,
        lr_scheduler_type="linear",
        seed=42,
        output_dir="outputs",
    ),
)

# train model
trainer.train()

# Save Lora adapters and tokenizer within the same file
model.save_pretrained("real_estate_model_lora") # Save LoRA adapters
tokenizer.save_pretrained("real_estate_model_lora") # Save tokenizer

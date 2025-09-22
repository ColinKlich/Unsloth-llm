import json
from datasets import Dataset
from unsloth import FastLanguageModel, FastModel
from transformers import TrainingArguments
from trl import SFTTrainer, SFTConfig
import torch

max_seq_length = 2048

# Load and preprocess dataset
with open('sample_real_estate_properties.json', 'r') as f:
    data = json.load(f)

    tuning_examples = []
    for item in data:
        tuning_examples.append(f"<|user|>{item['prompt']}<|assistant|>{json.dumps(item['response'])}<|endoftext|>")

dataset = Dataset.from_dict({"text": tuning_examples})

# Load model and tokenizer
model, tokenizer = FastModel.from_pretrained(
    model_name = "unsloth/Llama-3.2-3B-bnb-4bit",
    max_seq_length = 2048, # Choose any for long context!
    load_in_4bit = True,  # 4 bit quantization to reduce memory
)

# Do model patching and add fast LoRA weights
model = FastLanguageModel.get_peft_model(
    model,
    r = 16,
    target_modules = ["q_proj","v_proj"], # modifying just these two layers is sufficient to capture the Lora optimization
    lora_alpha = 16,
    lora_dropout = 0, # Supports any, but = 0 is optimized
    bias = "none",    # Supports any, but = "none" is optimized
    use_gradient_checkpointing = "unsloth", # True or "unsloth" for very long context
    max_seq_length = max_seq_length,
    use_rslora = False,  # We support rank stabilized LoRA
    loftq_config = None, # And LoftQ
)

# Trainer
trainer = SFTTrainer(
    model = model,
    tokenizer = tokenizer,
    train_dataset = dataset,
    eval_dataset = None, # Can set up evaluation!
    args = SFTConfig(
        dataset_text_field = "text",
        per_device_train_batch_size = 1,
        gradient_accumulation_steps = 4, # Use GA to mimic batch size!
        warmup_steps = 5,
        # num_train_epochs = 1, # Set this for 1 full training run.
        max_steps = 60,
        learning_rate = 2e-4, # Reduce to 2e-5 for long training runs
        logging_steps = 1,
        optim = "adamw_8bit",
        weight_decay = 0.01,
        lr_scheduler_type = "linear",
        seed = 3407,
        report_to = "none", # Use this for WandB etc
    ),
)

# train model
trainer.train(resume_from_checkpoint=True)

# Save Lora adapters and tokenizer within the same file
model.save_pretrained("real_estate_model_lora") # Save LoRA adapters
tokenizer.save_pretrained("real_estate_model_lora") # Save tokenizer

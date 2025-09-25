from modelling.modelling import initialize_model, save_model, setup_training, train
import json
from datasets import Dataset
from unsloth import FastModel

# set up the model training
unsloth_model, tokenizer, max_seq_length = initialize_model(
    base_model_name="unsloth/Llama-3.2-3B-bnb-4bit",
    max_seq_length=2048,
)

# Load and preprocess dataset
with open('sample_real_estate_properties.json', 'r') as f:
    data = json.load(f)

    tuning_examples = []
    for item in data:
        tuning_examples.append(f"<|user|>{item['prompt']}<|assistant|>{json.dumps(item['response'])}<|endoftext|>")

dataset = Dataset.from_dict({"text": tuning_examples})

trainer = setup_training(
    unsloth_model,
    tokenizer,
    dataset,
    max_seq_length=2048
)

trainer_stats = train(trainer)

# save the output to GGUF
save_model(
    unsloth_model, tokenizer, quantization_method="q5_k_m", output_dir="trained_model"
)
from unsloth import FastLanguageModel

model, tokenizer = FastLanguageModel.from_pretrained(
    model_name="real_estate_model_lora", # the Lora model generated from train.py
    max_seq_length=2048,
    dtype=None,
    load_in_4bit=True,
)

# Your prompt formatting for inference
alpaca_prompt = """Below is an instruction that describes a task, paired with an input that provides further context. Write a response that appropriately completes the request.

### Instruction:
{}

### Input:
{}

### Response:
{}"""

inputs = tokenizer(
[
    alpaca_prompt.format(
        "What are the key features of a 4-bedroom house in a suburban area?", # instruction
        "", # input
        "", # output - leave this empty for the model to generate
    )
], return_tensors="pt").to("cuda")

outputs = model.generate(**inputs, max_new_tokens=128, use_cache=True)
print(tokenizer.batch_decode(outputs))

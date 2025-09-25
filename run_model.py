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
        "Generate a detailed description for the following real estate property based on its features and location.",
        "Located in the heart of the city, Property #1 is a spacious 3-bedroom, 2-bathroom apartment on the 5th floor of a modern high-rise. The property boasts 1,200 square feet of living space, featuring an open-concept kitchen with stainless steel appliances, hardwood flooring throughout, and a private balcony with skyline views. It includes access to amenities such as a fitness center, rooftop pool, and 24/7 concierge services. The property is listed for $450,000 and is within walking distance to shops, restaurants, and public transport.",
        "", # output - leave this empty for the model to generate
    )
], return_tensors="pt").to("cuda")

outputs = model.generate(**inputs, max_new_tokens=128, use_cache=True)
print(tokenizer.batch_decode(outputs))

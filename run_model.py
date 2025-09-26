from unsloth import FastLanguageModel

model, tokenizer = FastLanguageModel.from_pretrained(
    model_name="real_estate_model_lora", # the Lora model generated from train.py
    max_seq_length=2048,
    dtype=None,
    load_in_4bit=True,
)

# Your prompt formatting for inference
prompt = """<|user|>
Located in the heart of the city, Property #1 is a spacious 3-bedroom, 2-bathroom apartment on the 5th floor of a modern high-rise. The property boasts 1,200 square feet of living space, featuring an open-concept kitchen with stainless steel appliances, hardwood flooring throughout, and a private balcony with skyline views. It includes access to amenities such as a fitness center, rooftop pool, and 24/7 concierge services. The property is listed for $450,000 and is within walking distance to shops, restaurants, and public transport.
<|assistant|>"""

inputs = tokenizer(
    prompt,
    return_tensors="pt").to("cuda")

input_ids_length = inputs.input_ids.shape[1]
outputs = model.generate(**inputs, max_new_tokens=512, use_cache=True)
generated_tokens = outputs[:, input_ids_length:]
print(tokenizer.batch_decode(generated_tokens)[0])

if __name__ == "__main__":
    from unsloth import FastLanguageModel
    import json
    from datasets import Dataset
    from trl import SFTTrainer, SFTConfig

    max_seq_length = 2048

    # Load dataset
    with open('sample_real_estate_properties.json', 'r') as f:
        data = json.load(f)

    # Load tokenizer along with model to get eos_token
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name="unsloth/Llama-3.2-3B-bnb-4bit",
        max_seq_length=max_seq_length,
        load_in_4bit=True,
    )

    eos = tokenizer.eos_token
    tuning_examples = []
    for item in data:
        tuning_examples.append(
            f"<|user|>{item['prompt']}<|assistant|>{json.dumps(item['response'])}{eos}"
        )

    dataset = Dataset.from_dict({"text": tuning_examples})

    # Add LoRA
    model = FastLanguageModel.get_peft_model(
        model,
        r=16,
        target_modules=["q_proj", "v_proj", "k_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        lora_alpha=16,
        lora_dropout=0,
        bias="none",
        use_gradient_checkpointing="unsloth",
        max_seq_length=max_seq_length,
        use_rslora=False,
        loftq_config=None,
    )

    # Trainer with dataset_num_proc=1
    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=dataset,
        args=SFTConfig(
            dataset_text_field="text",
            max_seq_length=max_seq_length,
            dataset_num_proc=1,  # ✅ FIX: disable multiprocessing
            per_device_train_batch_size=1,
            gradient_accumulation_steps=4,
            warmup_steps=5,
            # max_steps=120,
            learning_rate=2e-4, #recommended learning rate for LoRA
            num_train_epochs=1, # 1-3 is ideal for LoRA. Any more and we risk overfitting
            logging_steps=1,
            optim="adamw_8bit",
            weight_decay=0.01,
            lr_scheduler_type="linear",
            seed=3407,
            report_to="none",
        ),
    )

    trainer.train()

    # Save
    model.save_pretrained("real_estate_model_lora")
    tokenizer.save_pretrained("real_estate_model_lora")
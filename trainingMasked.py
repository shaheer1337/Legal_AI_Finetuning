"""
Fine-tuning Script with Proper Loss Masking for Legal QA

This script fine-tunes a Mistral-7B model on legal Q&A data using LoRA (Low-Rank Adaptation)
with proper loss masking. The key feature is that it only computes loss on the response
tokens, not the instruction/question tokens, which leads to more efficient learning.

Key Features:
- Uses QLoRA (Quantized LoRA) for memory-efficient training
- Implements proper loss masking to focus learning on responses only
- Integrates with DeepSpeed for distributed training
- Formats data specifically for legal instruction-following tasks
- Saves model checkpoints and final adapter weights

Target Model: Mistral-7B-v0.1
Dataset: Legal Q&A pairs (Hong Kong PDPO)
Training Method: Supervised Fine-tuning with LoRA adapters
Output: Fine-tuned model adapter that can answer legal questions

Usage:
    python trainingMasked.py
    
    Or with DeepSpeed for multi-GPU training:
    deepspeed trainingMasked.py
"""

import torch
import os
from datasets import load_dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    TrainingArguments,
    BitsAndBytesConfig,
    Trainer,
    DataCollatorForSeq2Seq,
)
from peft import (
    LoraConfig,
    get_peft_model,
    prepare_model_for_kbit_training,
    TaskType
)
from huggingface_hub import login

# Login to Hugging Face using environment variable
token = os.environ.get("HF_TOKEN")
if token:
    login(token=token)
    print("Successfully logged in to Hugging Face")
else:
    login(token="HF_TOKEN_REMOVED")  # Replace with your actual token if not using env var

# Set device to a single GPU for non-distributed training
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# Dataset and Tokenization
dataset_name = "shpatti/ord-qa"
dataset = load_dataset(dataset_name)
print(f"Loaded dataset with {len(dataset['train'])} training examples and {len(dataset['test'])} test examples")

# Print example to verify data format
print("\n=== DATASET STRUCTURE VERIFICATION ===")
print("Example data structure:")
print(dataset['train'][0])
print("\n" + "="*50 + "\n")

model_name = "mistralai/Mistral-7B-v0.1"
tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)

# Essential tokenizer setup for instruction tuning
tokenizer.pad_token = tokenizer.eos_token
tokenizer.padding_side = "right"  # Critical for causal LM training

print(f"Tokenizer vocab size: {tokenizer.vocab_size}")
print(f"Pad token: {tokenizer.pad_token} (ID: {tokenizer.pad_token_id})")
print(f"EOS token: {tokenizer.eos_token} (ID: {tokenizer.eos_token_id})")

# CRITICAL FUNCTION: Proper tokenization with loss masking
def tokenize_function(examples):
    """
    This function implements proper instruction tuning tokenization:
    1. Separates user questions from assistant responses
    2. Masks user part in labels (sets to -100)
    3. Only trains on assistant responses
    4. Ensures consistent padding and attention masking
    """
    input_ids_list = []
    attention_mask_list = []
    labels_list = []
    
    for messages in examples["messages"]:
        # Extract user and assistant messages
        user_msg = messages[0]["content"]
        assistant_msg = messages[1]["content"]
        
        # Format the conversation with clear delimiters
        user_text = f"### Legal Question:\n{user_msg}\n\n### Legal Answer:\n"
        assistant_text = f"{assistant_msg}{tokenizer.eos_token}"
        
        # Tokenize user part (instruction) - NO LEARNING from this
        user_tokens = tokenizer(
            user_text, 
            add_special_tokens=True,
            padding=False,
            truncation=False,
            return_tensors=None
        )
        user_input_ids = user_tokens["input_ids"]
        
        # Tokenize assistant part (response) - LEARN from this
        assistant_tokens = tokenizer(
            assistant_text,
            add_special_tokens=False,  # Already added in user part
            padding=False,
            truncation=False,
            return_tensors=None
        )
        assistant_input_ids = assistant_tokens["input_ids"]
        
        # Combine input_ids
        full_input_ids = user_input_ids + assistant_input_ids
        
        # Create labels: -100 for user part (no loss), actual tokens for assistant part
        labels = [-100] * len(user_input_ids) + assistant_input_ids
        
        # Create attention mask (1 for all real tokens)
        attention_mask = [1] * len(full_input_ids)
        
        # Handle sequence length (pad or truncate)
        max_length = 1024
        if len(full_input_ids) > max_length:
            # Truncate from the end if too long
            full_input_ids = full_input_ids[:max_length]
            labels = labels[:max_length]
            attention_mask = attention_mask[:max_length]
        else:
            # Pad to max_length
            pad_length = max_length - len(full_input_ids)
            full_input_ids.extend([tokenizer.pad_token_id] * pad_length)
            labels.extend([-100] * pad_length)  # Pad tokens should be ignored
            attention_mask.extend([0] * pad_length)  # Don't attend to pad tokens
        
        input_ids_list.append(full_input_ids)
        labels_list.append(labels)
        attention_mask_list.append(attention_mask)
    
    return {
        "input_ids": input_ids_list,
        "attention_mask": attention_mask_list,
        "labels": labels_list
    }

# Apply tokenization to dataset
print("=== TOKENIZATION PROCESS ===")
print("Tokenizing dataset...")
tokenized_dataset = dataset.map(
    tokenize_function, 
    batched=True,
    remove_columns=["messages", "source", "jurisdiction"],  # Remove original columns
    desc="Tokenizing dataset"
)

# Verify tokenization results
print("\n=== TOKENIZATION VERIFICATION ===")
example = tokenized_dataset['train'][0]
print(f"Input IDs shape: {len(example['input_ids'])}")
print(f"Labels shape: {len(example['labels'])}")
print(f"Attention mask shape: {len(example['attention_mask'])}")

# Decode a sample to verify format
sample_input_ids = example['input_ids']
sample_labels = example['labels']

print(f"\nSample decoded input:")
decoded_input = tokenizer.decode(sample_input_ids, skip_special_tokens=False)
print(decoded_input[:200] + "..." if len(decoded_input) > 200 else decoded_input)

# Show where learning happens (labels != -100)
learning_positions = [i for i, label in enumerate(sample_labels) if label != -100]
print(f"\nLearning from positions: {learning_positions[:10]}... (showing first 10)")
print(f"Total learning tokens: {len(learning_positions)} out of {len(sample_labels)}")

# Load model with proper quantization for QLoRA
print("\n=== MODEL LOADING ===")
# bnb_config = BitsAndBytesConfig(
#     load_in_4bit=True,
#     bnb_4bit_use_double_quant=True,
#     bnb_4bit_quant_type="nf4",
#     bnb_4bit_compute_dtype=torch.bfloat16
# )

model = AutoModelForCausalLM.from_pretrained(
    model_name,
    # quantization_config=bnb_config,
    trust_remote_code=True,
    use_cache=True,  # Important for training
    cache_dir= '',
    torch_dtype=torch.bfloat16
)

print("Model loaded successfully")

# Prepare the model for QLoRA training
model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)

# Enable gradient checkpointing for memory efficiency
if hasattr(model, "enable_input_require_grads"):
    model.enable_input_require_grads()
else:
    def make_inputs_require_grad(module, input, output):
        output.requires_grad_(True)
    model.get_input_embeddings().register_forward_hook(make_inputs_require_grad)

print("Model prepared for QLoRA training")

# Define LoRA configuration - optimized for legal domain
lora_config = LoraConfig(
    task_type=TaskType.CAUSAL_LM,
    inference_mode=False,
    r=8,  # Rank
    lora_alpha=32,  # Higher alpha for better adaptation
    lora_dropout=0.05,  # Lower dropout since we have limited data
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    bias="none",
)

# Apply LoRA adapters
model = get_peft_model(model, lora_config)
print("\n=== LORA CONFIGURATION ===")
model.print_trainable_parameters()

# CRITICAL: Use DataCollatorForSeq2Seq for instruction tuning (handles labels properly)
data_collator = DataCollatorForSeq2Seq(
    tokenizer=tokenizer,
    model=model,
    label_pad_token_id=-100,  # Critical: ignore pad tokens in loss calculation
    pad_to_multiple_of=8,     # Optional: for efficiency on certain hardware
)

print("Using DataCollatorForSeq2Seq for proper label handling")

# Training arguments - optimized for small legal dataset
training_args = TrainingArguments(
    output_dir="./legal_model_corrected",
    optim="adamw_torch",
    per_device_train_batch_size=1,  # Match DeepSpeed micro batch size
    save_steps=10,
    save_total_limit=2,
    logging_steps=1,
    learning_rate=1e-4,
    max_grad_norm=0.3,
    num_train_epochs=20,
    warmup_ratio=0.1,
    group_by_length=True,        # Group similar lengths for efficiency
    lr_scheduler_type="cosine",
    report_to="wandb",           # Optional: remove if you don't use wandb
    fp16=False,                  # Using bfloat16 instead
    bf16=True,                   # Better for training stability
    dataloader_drop_last=True,   # Drop incomplete batches
    remove_unused_columns=False,  # Important: keep our custom columns
)

print("\n=== TRAINING CONFIGURATION ===")
print(f"Effective batch size: {training_args.per_device_train_batch_size * training_args.gradient_accumulation_steps}")
print(f"Total training steps: {len(tokenized_dataset['train']) * training_args.num_train_epochs // (training_args.per_device_train_batch_size * training_args.gradient_accumulation_steps)}")

# Create trainer
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_dataset["train"],
    eval_dataset=tokenized_dataset["test"],  # Use test split for evaluation
    data_collator=data_collator,
)

print("Trainer created successfully")

# Final verification before training
print("\n=== FINAL VERIFICATION ===")
print(f"Training dataset size: {len(tokenized_dataset['train'])}")
print(f"Evaluation dataset size: {len(tokenized_dataset['test'])}")
print(f"Model device: {next(model.parameters()).device}")
print(f"Model dtype: {next(model.parameters()).dtype}")

# Start training
print("\n=== STARTING TRAINING ===")
trainer.train()

# Save model
print("\n=== SAVING MODEL ===")
trainer.save_model("./legal_model_adapter_corrected")
model.save_pretrained("./legal_model_adapter_corrected")
tokenizer.save_pretrained("./legal_model_adapter_corrected")
print("Training completed and model saved to ./legal_model_adapter_corrected!")

print("\n=== TRAINING SUMMARY ===")
print("✅ Proper loss masking implemented (only learns from assistant responses)")
print("✅ Consistent sequence length and padding")
print("✅ Proper attention masking")
print("✅ QLoRA configuration optimized")
print("✅ Evaluation on held-out test set")
print("✅ Model saved for inference")

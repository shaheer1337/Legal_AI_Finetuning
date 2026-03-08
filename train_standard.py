"""
Standard Fine-tuning Script with DeepSpeed Integration

This script provides a standard fine-tuning approach for legal Q&A using LoRA adapters
with DeepSpeed integration for distributed training. Unlike trainingMasked.py, this
version uses standard language modeling loss across the entire formatted text.

Key Features:
- LoRA (Low-Rank Adaptation) for parameter-efficient fine-tuning
- DeepSpeed integration for multi-GPU distributed training
- Environment-based HuggingFace authentication
- Legal Q&A data formatting with instruction templates
- Comprehensive training configuration with evaluation

Target Model: Mistral-7B-v0.1
Dataset: Legal Q&A pairs (shpatti/ord-qa)
Training Method: Standard supervised fine-tuning with LoRA
Output: Fine-tuned model adapter for legal question answering

Usage:
    # Single GPU training:
    python train_standard.py
    
    # Multi-GPU training with DeepSpeed:
    deepspeed train_standard.py
"""

from datasets import load_dataset
import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    TrainingArguments,
    BitsAndBytesConfig,
    Trainer,
    DataCollatorForLanguageModeling,
)
from peft import (
    LoraConfig,
    get_peft_model,
    prepare_model_for_kbit_training,
    TaskType
)
import os
from huggingface_hub import login

# Login to Hugging Face using environment variable
token = os.environ.get("HF_TOKEN")
if token:
    login(token=token)

# Set device to a single GPU for non-distributed training
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

# Dataset and Tokenization
dataset_name = "shpatti/ord-qa"
dataset = load_dataset(dataset_name)
print(f"Loaded dataset with {len(dataset['train'])} training examples and {len(dataset['test'])} test examples")

model_name = "mistralai/Mistral-7B-v0.1"
tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
tokenizer.pad_token = tokenizer.eos_token
tokenizer.padding_side = "right"  # Important for causaLM training

# Function to format data as instruction-response pairs
def format_instruction(examples):
    """Format prompt-response pairs as instruction tuning data."""
    text = []
    for prompt, response in zip(examples["prompt"], examples["response"]):
        # Format using a clear legal instruction template
        formatted_text = f"### Legal Question:\n{prompt}\n\n### Legal Answer:\n{response}"
        text.append(formatted_text)
    
    return {"text": text}

# Apply formatting before tokenization
formatted_dataset = dataset.map(format_instruction, batched=True, remove_columns=["prompt", "response", "source", "jurisdiction"])

# Print an example to verify formatting
print("\nExample of formatted data:")
print(formatted_dataset["train"][0]["text"])
print("\n" + "-"*50 + "\n")

# Function to tokenize the dataset
def tokenize_function(examples):
    return tokenizer(
        examples["text"],
        padding="max_length",
        truncation=True,
        max_length=1024,  # Adjust based on your data - legal QA is typically shorter
        return_tensors="pt"
    )

# Tokenize the dataset
tokenized_dataset = formatted_dataset.map(
    tokenize_function, 
    batched=True,
    remove_columns=["text"]
)

# Load model with quantization for QLoRA
model = AutoModelForCausalLM.from_pretrained(
    model_name,
    trust_remote_code=True,
    cache_dir='',
    use_cache=False,
    torch_dtype=torch.bfloat16
)

# Prepare the model for QLoRA training
model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)

# Enable gradient checkpointing for memory efficiency
if hasattr(model, "enable_input_require_grads"):
    model.enable_input_require_grads()
else:
    def make_inputs_require_grad(module, input, output):
        output.requires_grad_(True)
    model.get_input_embeddings().register_forward_hook(make_inputs_require_grad)

# Define LoRA configuration - optimized for legal domain
lora_config = LoraConfig(
    task_type=TaskType.CAUSAL_LM,
    inference_mode=False,
    r=16,  # Rank
    lora_alpha=32,  # Higher alpha for better adaptation
    lora_dropout=0.05,  # Lower dropout since we have limited data
    target_modules=["q_proj", "k_proj", "v_proj", "up_proj", "down_proj", "gate_proj"],
    bias="none",
)

# Apply LoRA adapters
model = get_peft_model(model, lora_config)
model.print_trainable_parameters()

# Data collator for language modeling
data_collator = DataCollatorForLanguageModeling(
    tokenizer=tokenizer,
    mlm=False
)

# Training arguments - optimized for small legal dataset
training_args = TrainingArguments(
    output_dir="./legal_model",
    per_device_train_batch_size=1,
    gradient_accumulation_steps=1,
    optim="adamw_torch",
    save_steps=5,
    save_total_limit=2,  # Only keep the 2 most recent checkpoints
    logging_steps=1,
    learning_rate=1e-4,  # Slightly lower learning rate for domain specialization
    max_grad_norm=0.3,
    num_train_epochs=20,  # More epochs since dataset is small
    warmup_ratio=0.1,
    group_by_length=True,
    lr_scheduler_type="cosine",
    report_to="wandb",
    fp16=True,
    deepspeed="ds_config.json",  # Path to DeepSpeed config file 
)

# Create trainer
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_dataset["train"],
    eval_dataset=tokenized_dataset["test"],  # Use test split for evaluation
    data_collator=data_collator,
)

# Fine-tune the model
trainer.train()

# Save model
trainer.save_model("./legal_model_adapter")
model.save_pretrained("./legal_model_adapter")
tokenizer.save_pretrained("./legal_model_adapter")
print("Training completed and model saved!")
# Mistral Fine-Tuning Project Plan

## Project Overview
- **Objective**: Fine-tune Mistral LLM on touch rugby dataset
- **Infrastructure**: 4x NVIDIA RTX 4090 GPUs across 2 Linux servers
- **Dataset**: [Trelis/touch-rugby-comprehensive-qa](https://huggingface.co/datasets/Trelis/touch-rugby-comprehensive-qa)
- **Training Strategy**: QLoRA for efficient parameter-efficient fine-tuning
- **Distribution Strategy**: Accelerate library for simplified multi-GPU training
- **Evaluation Strategy**: Using vLLM for efficient inference and metrics calculation

## Phase 1: Project Setup

- [ ] Create project directory structure
```bash
mkdir -p scripts data logs checkpoints
```

- [ ] Set up Python virtual environment
```bash
python -m venv venv
source venv/bin/activate
```

- [ ] Install dependencies
```bash
# Core libraries for training
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
pip install transformers datasets accelerate bitsandbytes evaluate
pip install peft trl  # For QLoRA fine-tuning and supervised fine-tuning

# For evaluation
pip install vllm

# Optional utilities
pip install wandb  # For experiment tracking
pip install huggingface-hub  # For model sharing
```

## Phase 2: Data Preparation

- [ ] Examine dataset structure
```bash
python -c "from datasets import load_dataset; ds = load_dataset('Trelis/touch-rugby-comprehensive-qa'); print(ds); print(ds['train'][0])"
```

- [ ] Create data preparation script
```bash
# Create scripts/prepare_data.py
# Run: python scripts/prepare_data.py
```

## Phase 3: Configuration

- [ ] Create Accelerate config for distributed training
```bash
# Run accelerate config
accelerate config
```

- [ ] Set up hostfile for multi-node training (if not using accelerate)
```bash
# Create hostfile.txt with server IPs (only needed as fallback)
```

## Phase 4: Model Training

- [ ] Implement training script
```bash
# Create scripts/train.py
```

- [ ] Test training on single GPU
```bash
python scripts/train.py --single_gpu
```

- [ ] Run training on a single GPU
```bash
# Single GPU training
python train.py
```

- [ ] Run multi-GPU training with QLoRA
```bash
# Install missing TRL package if needed
pip install trl

# Use torchrun for proper distributed training with SFTTrainer and FSDP
torchrun --nproc_per_node=2 train.py
```

## Phase 5: Model Evaluation

- [ ] Implement vLLM evaluation script
```bash
# Create scripts/evaluate_vllm.py
```

- [ ] Create batch evaluation script for metrics
```bash
# Create scripts/batch_evaluate.py
```

- [ ] Run evaluations and collect metrics
```bash
python scripts/evaluate_vllm.py
python scripts/batch_evaluate.py
```

## Phase 6: Analysis & Optimization

- [ ] Analyze training performance
- [ ] Optimize hyperparameters if needed
- [ ] Compare with baseline performance

## Code Snippets

### Data Preparation Script
```python
# scripts/prepare_data.py
from datasets import load_dataset

def prepare_dataset():
    dataset = load_dataset("Trelis/touch-rugby-comprehensive-qa")
    
    # Inspect the dataset structure
    print(dataset)
    print(dataset["train"][0])
    
    return dataset

if __name__ == "__main__":
    prepare_dataset()
```

### Accelerate Configuration Example
```yaml
# Example accelerate config.yaml
compute_environment: LOCAL_MACHINE
deepspeed_config: {}
distributed_type: MULTI_GPU
downcast_bf16: 'no'
machine_rank: 0
main_training_function: main
mixed_precision: fp16
num_machines: 1
num_processes: 2
rdzv_backend: static
same_network: true
tpu_env: []
tpu_use_cluster: false
tpu_use_sudo: false
use_cpu: false
```

### Training Script Structure with QLoRA and Accelerate
```python
# scripts/train.py
import os
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    TrainingArguments,
    Trainer,
    DataCollatorForLanguageModeling,
    BitsAndBytesConfig
)
from datasets import load_dataset
import torch
from peft import (
    LoraConfig,
    get_peft_model,
    prepare_model_for_kbit_training,
    TaskType
)
from accelerate import Accelerator

# Initialize accelerator
accelerator = Accelerator()

# Load model and tokenizer
model_name = "mistralai/Mistral-7B-v0.1"
tokenizer = AutoTokenizer.from_pretrained(model_name)
tokenizer.pad_token = tokenizer.eos_token

# Format instruction data
def format_instruction(example):
    """Format as instruction tuning data"""
    return {
        "text": f"Question: {example['question']}\nAnswer: {example['answer']}"
    }

# Tokenize function
def tokenize_function(examples):
    return tokenizer(examples["text"], padding="max_length", truncation=True, max_length=512)

# Load and prepare dataset
dataset = load_dataset("Trelis/touch-rugby-comprehensive-qa")
dataset = dataset.map(format_instruction)
tokenized_dataset = dataset.map(tokenize_function, batched=True, remove_columns=["question", "answer"])

# Training arguments
training_args = TrainingArguments(
    output_dir="./checkpoints",
    per_device_train_batch_size=2,
    gradient_accumulation_steps=8,
    gradient_checkpointing=True,
    num_train_epochs=3,
    save_steps=500,
    logging_steps=100,
    learning_rate=2e-4,
    fp16=True,
    report_to="wandb",
)

# Load model with quantization for QLoRA
model = AutoModelForCausalLM.from_pretrained(
    model_name,
    load_in_4bit=True,
    device_map="auto",
    torch_dtype=torch.float16,
    quantization_config=BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
    ),
)

# Prepare model for QLoRA fine-tuning
model = prepare_model_for_kbit_training(model)

# Define LoRA configuration
lora_config = LoraConfig(
    task_type=TaskType.CAUSAL_LM,
    inference_mode=False,
    r=8,  # Rank
    lora_alpha=32,
    lora_dropout=0.1,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
)

# Apply LoRA adapters
model = get_peft_model(model, lora_config)
model.print_trainable_parameters()  # Shows % of trainable params

# Create trainer
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_dataset["train"],
    data_collator=DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False),
)

# Prepare everything with accelerator
trainer = accelerator.prepare(trainer)

# Fine-tune model
trainer.train()

# Save model
if accelerator.is_main_process:
    model.save_pretrained("./final_model_adapter")
    tokenizer.save_pretrained("./final_model_adapter")
```

### Evaluation Script with vLLM
```python
# scripts/evaluate_vllm.py
from vllm import LLM, SamplingParams
from datasets import load_dataset
import time

# Load the fine-tuned model using vLLM
model_path = "./final_model_adapter"
llm = LLM(model=model_path, tensor_parallel_size=2)  # Use 2 GPUs for inference

# Load test questions
dataset = load_dataset("Trelis/touch-rugby-comprehensive-qa", split="test")

# Sampling parameters
sampling_params = SamplingParams(
    temperature=0.7,
    top_p=0.95,
    max_tokens=256
)

# Test on some examples and measure latency
for i in range(5):
    question = dataset[i]["question"]
    reference_answer = dataset[i]["answer"]
    
    prompt = f"Question: {question}\nAnswer:"
    
    # Measure inference time
    start_time = time.time()
    outputs = llm.generate([prompt], sampling_params)
    end_time = time.time()
    
    response = outputs[0].outputs[0].text
    latency = end_time - start_time
    
    print(f"Question: {question}")
    print(f"Model answer: {response}")
    print(f"Reference: {reference_answer}")
    print(f"Inference latency: {latency:.2f} seconds")
    print("-" * 50)
```

## Notes and References

- DeepSpeed documentation: https://www.deepspeed.ai/getting-started/
- vLLM documentation: https://vllm.readthedocs.io/
- Hugging Face Transformers: https://huggingface.co/docs/transformers/index
- Mistral model card: https://huggingface.co/mistralai/Mistral-7B-v0.1

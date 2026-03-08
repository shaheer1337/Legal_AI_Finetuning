# Legal AI Fine-tuning Project

This repository contains comprehensive code and resources for fine-tuning large language models (LLMs) on legal data, specifically focusing on Hong Kong's Personal Data (Privacy) Ordinance (PDPO). The project provides multiple training approaches and evaluation tools for creating specialized legal AI assistants.

## Project Overview

This project demonstrates various approaches to fine-tune LLMs like Mistral-7B to improve their understanding of legal concepts and ability to provide accurate responses to questions related to privacy law. The project includes multiple training scripts with different optimization strategies, from basic single-GPU training to advanced distributed training with proper loss masking.

## Repository Contents

### Training Scripts
- `trainingMasked.py` - Advanced fine-tuning with proper loss masking (recommended)
- `train_standard.py` - Standard fine-tuning with DeepSpeed integration for multi-GPU
- `train.py` - Basic single-GPU training script with manual token configuration

### Evaluation and Dataset Management
- `evaluate_model.py` - Comprehensive model evaluation and comparison script
- `upload_dataset.py` - Dataset upload and management for HuggingFace Hub
- `data/prepare_data.py` - Dataset preparation and exploration utility

### Configuration and Data
- `ds_config.json` - DeepSpeed configuration for distributed training
- `ord-qa.txt` - Training dataset with Q&A pairs about the PDPO
- `eval-qa.txt` - Evaluation dataset for testing model performance
- `mistral_finetuning_plan.md` - Project planning and methodology documentation

## Dataset

The training data consists of Q&A pairs from Hong Kong's Personal Data (Privacy) Ordinance, formatted with explicit section references and verbatim legal content. The evaluation dataset contains specialized prompts to test the model on:

- Verbatim recall of legal provisions
- Conceptual understanding of legal principles
- Completeness of responses to legal questions

**Available Datasets:**
- `shpatti/ord-qa` - Q&A style dataset (main training data)
- `ddaboss/ordinance.txt` - Complete ordinance text
- `Trelis/touch-rugby-comprehensive-qa` - Alternative dataset for experimentation

## Model Evaluation

The project includes a comprehensive evaluation system (`evaluate_model.py`) that:

- Loads both base and fine-tuned models with proper LoRA adapter handling
- Generates side-by-side comparisons on evaluation prompts
- Tests specific legal knowledge from training data
- Provides verification that models are actually different
- Outputs detailed performance analysis

**Evaluation Features:**
- Proper PeftModel loading for fine-tuned models
- Consistent prompt formatting matching training templates
- Legal knowledge verification tests
- Response quality comparison

## Training Approaches

This project provides three different training approaches, each optimized for different use cases:

### 1. Advanced Training with Loss Masking (`trainingMasked.py`) - **Recommended**

The most sophisticated approach that implements proper loss masking to only compute loss on response tokens, leading to more efficient learning:

- **Key Feature**: Loss masking - only trains on response tokens, not instruction tokens
- **Base Model**: Mistral-7B-v0.1
- **Method**: QLoRA with DeepSpeed integration
- **Best For**: Production-quality legal AI systems
- **Memory**: Optimized with gradient checkpointing and BF16 precision

### 2. Standard Training with DeepSpeed (`train_standard.py`)

Standard fine-tuning approach with DeepSpeed integration for distributed training:

- **Base Model**: Mistral-7B-v0.1
- **Training Framework**: Hugging Face Transformers & PEFT with DeepSpeed
- **Authentication**: Environment-based (HF_TOKEN)
- **Best For**: Multi-GPU training and experimentation
- **LoRA Configuration**:
  - Rank: 16, Alpha: 32, Dropout: 0.05
  - Target modules: Query, Key, Value, Up/Down projection, Gate projection layers

### 3. Basic Training (`train.py`)

Simple single-GPU training script for basic setups:

- **Base Model**: Mistral-7B-v0.1
- **Training Framework**: Hugging Face Transformers & PEFT
- **Authentication**: Manual token replacement required
- **Best For**: Learning, testing, and single-GPU environments
- **Precision**: FP16 for memory efficiency

## Environment Setup

1. **Create a virtual environment:**
```bash
python -m venv venv
source venv/bin/activate  # On Linux/Mac
# or
venv\Scripts\activate     # On Windows
```

2. **Install dependencies:**
```bash
pip install torch>=2.0.0 transformers>=4.30.0 datasets peft deepspeed
pip install huggingface_hub wandb bitsandbytes accelerate
```

3. **Set up authentication:**
```bash
# For train_standard.py, trainingMasked.py, and upload_dataset.py
export HF_TOKEN="your_huggingface_token"

# For train.py, manually edit the file and replace "Your_HF_Token_Here"
```

## Project Structure

```
finetune_test/
├── README.md                     # This file
├── trainingMasked.py            # Advanced training with loss masking (recommended)
├── train_standard.py            # Standard training with DeepSpeed
├── train.py                     # Basic single-GPU training
├── evaluate_model.py            # Model evaluation and comparison
├── upload_dataset.py            # Dataset management
├── ds_config.json               # DeepSpeed configuration
├── ord-qa.txt                   # Training dataset
├── eval-qa.txt                  # Evaluation dataset
├── mistral_finetuning_plan.md   # Project planning docs
└── data/
    └── prepare_data.py          # Dataset preparation utility
```

## Running the Code

### Recommended: Advanced Training with Loss Masking

```bash
# Single GPU training
python trainingMasked.py

# Multi-GPU training with DeepSpeed
deepspeed trainingMasked.py
```

### Standard Training with DeepSpeed

```bash
# Single GPU
python train_standard.py

# Multi-GPU with DeepSpeed
deepspeed train_standard.py
```

### Basic Training (Single GPU)

```bash
# First, edit train.py and replace "Your_HF_Token_Here" with your actual token
python train.py
```

### Model Evaluation

```bash
# Update the checkpoint path in evaluate_model.py, then run:
python evaluate_model.py
```

### Dataset Management

```bash
# Upload/update dataset to HuggingFace Hub
export HF_TOKEN="your_token_here"
python upload_dataset.py

# Explore dataset structure
python data/prepare_data.py
```


## Technical Requirements

- **GPU**: NVIDIA GPUs with at least 12GB VRAM each (24GB+ recommended for advanced training)
- **CUDA**: 11.8 or higher
- **Python**: 3.10 or higher
- **System RAM**: 16GB+ (32GB+ recommended for large models)
- **Storage**: 50GB+ free space for models and checkpoints

## Key Features

### Advanced Loss Masking (`trainingMasked.py`)
- Only computes loss on response tokens, not instruction tokens
- More efficient learning for instruction-following tasks
- Better convergence and performance

### Comprehensive Evaluation
- Side-by-side comparison of base vs fine-tuned models
- Legal knowledge verification tests
- Proper model loading with LoRA adapters

### Multiple Training Strategies
- Basic single-GPU training for experimentation
- DeepSpeed integration for multi-GPU scaling
- Environment-based vs manual authentication options

### Dataset Management
- HuggingFace Hub integration
- Automatic train/test splitting
- Metadata preservation and management

## Results

The fine-tuned models demonstrate significant improvements in:

- **Legal Accuracy**: Precise recall of specific PDPO sections and provisions
- **Response Completeness**: More comprehensive answers to legal questions
- **Domain Language**: Proper use of formal legal terminology and structure
- **Contextual Understanding**: Better grasp of legal concepts and relationships

**Evaluation demonstrates that the loss-masking approach (`trainingMasked.py`) typically yields the best results for instruction-following tasks.**

## Troubleshooting

### Common Issues

1. **"PeftModel not found" errors**: Ensure you have the correct version of the `peft` library installed
2. **CUDA out of memory**: Reduce batch size or enable gradient checkpointing
3. **HuggingFace authentication errors**: Verify your HF_TOKEN is set correctly
4. **Model loading errors**: Check that checkpoint paths exist and contain the required files

### Performance Tips

- Use `trainingMasked.py` for best instruction-following performance
- Enable DeepSpeed for multi-GPU training to reduce memory usage per GPU
- Use gradient checkpointing if experiencing memory issues
- Monitor training with Weights & Biases (wandb) integration

## Future Work

- **Dataset Expansion**: Incorporate additional legal texts and jurisdictions
- **Multi-jurisdictional Support**: Extend beyond Hong Kong PDPO to other legal systems
- **Retrieval-Augmented Generation**: Combine fine-tuning with RAG for up-to-date legal information
- **Case Law Integration**: Include judicial decisions and interpretive materials
- **Advanced Evaluation Metrics**: Implement specialized legal accuracy metrics

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes with appropriate documentation
4. Test your changes thoroughly
5. Submit a pull request with a detailed description

## License

This project is provided for educational and research purposes. Please ensure compliance with all applicable laws and regulations when using this code for legal AI applications.

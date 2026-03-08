"""
Model Evaluation and Comparison Script

This comprehensive evaluation script compares the performance of a base model
(Mistral-7B-v0.1) against its fine-tuned version for legal Q&A tasks. It loads
both models and generates side-by-side comparisons on evaluation prompts.

Key Features:
- Loads base model and fine-tuned model with LoRA adapters
- Uses PeftModel for proper adapter loading
- Generates responses with consistent formatting
- Provides side-by-side comparison of model outputs
- Tests specific legal knowledge from training data
- Includes verification tests to ensure models are different

Input Requirements:
- eval-qa.txt: JSON file with evaluation prompts
- Fine-tuned model checkpoint directory
- Base model (Mistral-7B-v0.1) access

Usage:
    1. Update finetuned_model_path to point to your checkpoint
    2. Run: python evaluate_model.py
    
The script will output detailed comparisons showing how fine-tuning
has improved the model's legal knowledge and response quality.
"""

# filepath: /home/shaheer/Documents/finetune_test/evaluate_model.py

import json
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel  # This is the key import you were missing!

# Configuration
base_model_name = "mistralai/Mistral-7B-v0.1"
finetuned_model_path = "./legal_model_corrected/checkpoint-20"  # Update to your actual path

try:
    # Load evaluation prompts
    with open("eval-qa.txt", "r") as f:
        content = "\n".join(line for line in f if not line.strip().startswith("//"))
        eval_data = json.loads(content)
    evaluation_set = eval_data.get("evaluation_set", [])
except Exception as e:
    print(f"Error loading eval-qa.txt: {e}")
    evaluation_set = [
        {"prompt": "What does Section 26(1) say about erasing personal data?", "evaluates": "Erasure rules"},
        {"prompt": "What must be recorded in a data user's log book under the PDPO?", "evaluates": "Log book requirements"}
    ]

print("Loading base model and tokenizer...")
base_tokenizer = AutoTokenizer.from_pretrained(base_model_name)
base_tokenizer.pad_token = base_tokenizer.eos_token

base_model = AutoModelForCausalLM.from_pretrained(
    base_model_name,
    torch_dtype=torch.bfloat16,  # Match your training dtype
    device_map="auto"
)
base_model.eval()

print("Loading fine-tuned model with LoRA adapters...")
# Step 1: Load base model for fine-tuned version
ft_base_model = AutoModelForCausalLM.from_pretrained(
    base_model_name,
    torch_dtype=torch.bfloat16,  # Match your training dtype
    device_map="auto"
)

# Step 2: Load LoRA adapters using PeftModel.from_pretrained() - THIS IS THE FIX!
ft_model = PeftModel.from_pretrained(
    ft_base_model, 
    finetuned_model_path,
    is_trainable=False  # Set to False for inference
)
ft_model.eval()

# Step 3: Load tokenizer from fine-tuned model directory
ft_tokenizer = AutoTokenizer.from_pretrained(finetuned_model_path)
ft_tokenizer.pad_token = ft_tokenizer.eos_token

print("Models loaded successfully")

# Verify the models are actually different
print(f"Base model parameters: {sum(p.numel() for p in base_model.parameters()):,}")
print(f"Fine-tuned model trainable parameters: {ft_model.get_nb_trainable_parameters()}")

# Function for base model response
def generate_base_response(prompt, max_new_tokens=256):
    inputs = base_tokenizer(prompt, return_tensors="pt").to(base_model.device)
    
    with torch.no_grad():
        outputs = base_model.generate(
            **inputs, 
            max_new_tokens=max_new_tokens,
            temperature=0.1,  # Lower temperature for more focused responses
            do_sample=True,
            pad_token_id=base_tokenizer.eos_token_id,
            eos_token_id=base_tokenizer.eos_token_id,
        )
    
    response = base_tokenizer.decode(outputs[0], skip_special_tokens=True)
    # Remove the prompt from the response
    response = response[len(prompt):].strip()
    return response

# Function for fine-tuned model response - CRITICAL: Use same format as training
def generate_ft_response(prompt, max_new_tokens=256):
    # Use the EXACT same format as your training data
    formatted_prompt = f"### Legal Question:\n{prompt}\n\n### Legal Answer:"
    
    inputs = ft_tokenizer(formatted_prompt, return_tensors="pt").to(ft_model.device)
    
    with torch.no_grad():
        outputs = ft_model.generate(
            **inputs, 
            max_new_tokens=max_new_tokens,
            temperature=0.1,  # Lower temperature for legal precision
            do_sample=True,
            pad_token_id=ft_tokenizer.eos_token_id,
            eos_token_id=ft_tokenizer.eos_token_id,
        )
    
    full_response = ft_tokenizer.decode(outputs[0], skip_special_tokens=True)
    
    # Extract only the answer part
    if "### Legal Answer:" in full_response:
        answer = full_response.split("### Legal Answer:")[-1].strip()
    else:
        # Fallback if format is different
        answer = full_response[len(formatted_prompt):].strip()
    
    return answer

# Quick verification test
print("\n=== QUICK VERIFICATION TEST ===")
test_prompt = "What is the short title of the Personal Data (Privacy) Ordinance?"
print(f"Test prompt: {test_prompt}")

base_resp = generate_base_response(test_prompt, max_new_tokens=50)
ft_resp = generate_ft_response(test_prompt, max_new_tokens=50)

print(f"Base model response: {base_resp[:100]}...")
print(f"Fine-tuned response: {ft_resp[:100]}...")

if base_resp.strip() == ft_resp.strip():
    print("⚠️  WARNING: Responses are identical - model loading might have failed!")
else:
    print("✅ Models are generating different responses - loading successful!")

# Process each evaluation prompt
print("\n\n" + "="*80)
print("COMPARING MODEL RESPONSES")
print("="*80)

for i, item in enumerate(evaluation_set):
    prompt = item["prompt"]
    evaluates = item.get("evaluates", "Not specified")
    
    print(f"\n[PROMPT {i+1}]: {prompt}")
    print(f"Evaluation focus: {evaluates}")
    
    print("\n[BASE MODEL RESPONSE]:")
    try:
        base_response = generate_base_response(prompt)
        print(base_response)
    except Exception as e:
        print(f"Error: {e}")
    
    print("\n[FINE-TUNED MODEL RESPONSE]:")
    try:
        ft_response = generate_ft_response(prompt)
        print(ft_response)
    except Exception as e:
        print(f"Error: {e}")
    
    print("\n" + "-"*80)

print("\nEvaluation complete!")

# Test specific legal knowledge that should be in your training data
print("\n" + "="*80)
print("TESTING SPECIFIC LEGAL KNOWLEDGE FROM TRAINING DATA")
print("="*80)

training_test_prompts = [
    "What is the short title of the Personal Data (Privacy) Ordinance?",
    "Does the PDPO apply to the Hong Kong government?", 
    "How long do companies have to respond to data access requests?",
    "What does Section 26(1) say about erasing personal data?"
]

for prompt in training_test_prompts:
    print(f"\nPrompt: {prompt}")
    print("Fine-tuned response:")
    try:
        response = generate_ft_response(prompt, max_new_tokens=100)
        print(response)
    except Exception as e:
        print(f"Error: {e}")
    print("-" * 40)
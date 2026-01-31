#!/usr/bin/env python3
"""
Test inference script for MedGemma 1.5-4B-IT
Medical Q&A and text generation
"""

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
import os

def main():
    # Model path
    model_path = "/vol/ideadata/ac54awik/medgemma-1.5-4b-docker/work_dirs/medgemma-1.5-4b-it"
    
    # Check if model exists
    if not os.path.exists(model_path):
        print(f"Model not found at {model_path}")
        print("Please download the model first:")
        print("huggingface-cli download google/medgemma-1.5-4b-it --local-dir work_dirs/medgemma-1.5-4b-it")
        return
    
    print("Loading MedGemma 1.5-4B-IT model...")
    print(f"CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
    
    # Load tokenizer and model
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        device_map="auto",
        torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32
    )
    
    print(f"Model loaded successfully on device: {model.device}")
    print("=" * 80)
    
    # Test prompts
    test_prompts = [
        "What are the common symptoms of pneumonia?",
        "Describe the chest CT findings for a patient with COVID-19 pneumonia.",
        "Erklären Sie die Symptome einer Lungenentzündung auf Deutsch."  # German test
    ]
    
    for i, prompt in enumerate(test_prompts, 1):
        print(f"\nTest {i}/3")
        print("-" * 80)
        print(f"PROMPT: {prompt}")
        print("-" * 80)
        
        # Tokenize
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
        
        # Generate
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=256,
                temperature=0.7,
                top_p=0.9,
                do_sample=True
            )
        
        # Decode
        response = tokenizer.decode(outputs[0], skip_special_tokens=True)
        print(f"RESPONSE:\n{response}")
        print("=" * 80)

if __name__ == "__main__":
    main()

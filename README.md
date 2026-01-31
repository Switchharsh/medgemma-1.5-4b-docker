# MedGemma 1.5-4B-IT Docker Setup

## Overview
MedGemma is Google's medical language model based on Gemma architecture, fine-tuned for medical Q&A and text generation.

**Model**: `google/medgemma-1.5-4b-it`
- **Size**: 4B parameters (instruction-tuned)
- **Type**: Text-only medical LLM
- **Use Cases**: Medical Q&A, clinical note generation, medical text understanding
- **License**: Gemma Terms of Use

## Setup

### 1. Environment Setup
```bash
conda create -n medgemma-env python=3.10 -y
conda activate medgemma-env
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
pip install transformers accelerate sentencepiece
```

### 2. Download Model
```bash
export HF_HOME=/vol/ideadata/ac54awik/.cache/huggingface
huggingface-cli login
huggingface-cli download google/medgemma-1.5-4b-it --local-dir work_dirs/medgemma-1.5-4b-it
```

### 3. Test Inference
```bash
cd /vol/ideadata/ac54awik/medgemma-1.5-4b-docker
python scripts/test_inference.py
```

## Usage

### Basic Medical Q&A
```python
from transformers import AutoTokenizer, AutoModelForCausalLM

model_path = "work_dirs/medgemma-1.5-4b-it"
tokenizer = AutoTokenizer.from_pretrained(model_path)
model = AutoModelForCausalLM.from_pretrained(
    model_path,
    device_map="auto",
    torch_dtype=torch.float16
)

prompt = "What are the symptoms of pneumonia?"
inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
outputs = model.generate(**inputs, max_new_tokens=256)
print(tokenizer.decode(outputs[0], skip_special_tokens=True))
```

## Docker
Coming soon - containerized deployment

## Notes
- Smaller model (4B) - faster inference, lower memory
- Good for Q&A and shorter medical text generation
- Requires HuggingFace authentication for download

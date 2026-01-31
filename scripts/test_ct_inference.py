#!/usr/bin/env python3
"""
Test MedGemma 1.5-4B with CT scans from CT-RATE dataset
Preprocessing approach based on MedGemma documentation
"""

import torch
from transformers import AutoProcessor, AutoModelForImageTextToText
from PIL import Image
import numpy as np
import nibabel as nib
import os

def preprocess_ct_for_medgemma(nifti_path, use_all_slices=True):
    """
    Preprocess complete CT scan for MedGemma 1.5 4B
    
    MedGemma 1.5 4B supports 128K context (can handle ~500 images at 256 tokens each)
    Processes ALL slices from CT-RATE scans (~251 slices = ~64K tokens)
    
    Args:
        nifti_path: Path to NIfTI CT scan
        use_all_slices: If True, processes all slices; if False, uses 32 evenly-spaced
    
    Returns:
        List of PIL Images (grayscale, 896x896)
    """
    print(f"Loading CT scan from: {nifti_path}")
    
    # Load NIfTI file
    nifti = nib.load(nifti_path)
    data = nifti.get_fdata()
    print(f"Original CT shape: {data.shape}")
    
    # CT-RATE specific: Convert to HU
    # CT-RATE stores values in [0, 4095] range
    hu_data = (data / 4095.0) * 2000 - 1000
    
    # Process ALL slices or subsample
    D = hu_data.shape[2]
    if use_all_slices:
        slice_indices = np.arange(D)
        print(f"Processing ALL {D} slices (complete volumetric data)")
    else:
        slice_indices = np.linspace(0, D - 1, 32, dtype=int)
        print(f"Processing 32 evenly-spaced slices from {D} total")
    
    # Window to [-1000, 1000] HU and normalize to [0, 255]
    hu_data = np.clip(hu_data, -1000, 1000)
    normalized = ((hu_data + 1000) / 2000 * 255).astype(np.uint8)
    
    # Extract slices and convert to PIL Images
    images = []
    from scipy.ndimage import zoom
    
    for i, idx in enumerate(slice_indices):
        slice_2d = normalized[:, :, idx]
        
        # Resize to 896x896 (MedGemma's expected resolution)
        h, w = slice_2d.shape
        zoom_factors = (896 / h, 896 / w)
        resized = zoom(slice_2d, zoom_factors, order=1)
        
        # Convert to PIL Image (grayscale)
        # MedGemma will handle conversion to RGB internally
        pil_img = Image.fromarray(resized.astype(np.uint8), mode='L')
        images.append(pil_img)
        
        # Progress indicator
        if (i + 1) % 50 == 0 or (i + 1) == len(slice_indices):
            print(f"Processed {i + 1}/{len(slice_indices)} slices...")
    
    print(f"✓ Preprocessed {len(images)} slices to 896×896 resolution")
    print(f"  Estimated tokens: {len(images) * 256:,}")
    return images

def main():
    model_path = "/vol/ideadata/ac54awik/medgemma-1.5-4b-docker/work_dirs/medgemma-1.5-4b-it"
    
    if not os.path.exists(model_path):
        print(f"Model not found at {model_path}")
        print("Please download first: bash setup.sh")
        return
    
    # Path to your CT scan
    ct_scan_path = "/vol/ideadata/ac54awik/medm-vl-docker/test_data/raw/valid_1_a_1.nii.gz"
    
    if not os.path.exists(ct_scan_path):
        print(f"CT scan not found at {ct_scan_path}")
        return
    
    print("=" * 80)
    print("MedGemma 1.5-4B: Complete CT Volume Analysis")
    print("=" * 80)
    print(f"CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
    
    print("\nLoading model...")
    processor = AutoProcessor.from_pretrained(model_path)
    model = AutoModelForImageTextToText.from_pretrained(
        model_path,
        torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
        device_map="auto"
    )
    print("✓ Model loaded")
    
    print("\n" + "=" * 80)
    print("Preprocessing complete CT volume")
    print("=" * 80)
    # Process ALL slices from the CT scan
    ct_images = preprocess_ct_for_medgemma(ct_scan_path, use_all_slices=True)
    
    print("\n" + "=" * 80)
    print("Generating comprehensive radiology report from complete volume")
    print("=" * 80)
    
    # Build content with ALL slices
    content = []
    for img in ct_images:
        content.append({"type": "image", "image": img})
    
    # Prompt for comprehensive report
    content.append({
        "type": "text", 
        "text": f"These are {len(ct_images)} sequential axial slices from a complete chest CT scan, ordered from superior to inferior. Generate a comprehensive radiology report with FINDINGS and IMPRESSION sections."
    })
    
    messages = [{"role": "user", "content": content}]
    
    print(f"Tokenizing {len(ct_images)} images...")
    inputs = processor.apply_chat_template(
        messages,
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
        return_tensors="pt"
    ).to(model.device, dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32)
    
    input_len = inputs["input_ids"].shape[-1]
    print(f"Total input tokens: {input_len:,}")
    
    print("\nGenerating report (processing complete volume)...")
    with torch.inference_mode():
        generation = model.generate(
            **inputs, 
            max_new_tokens=512,
            do_sample=False  # Greedy decoding for consistency
        )
        generation = generation[0][input_len:]
    
    response = processor.decode(generation, skip_special_tokens=True)
    
    print("\n" + "=" * 80)
    print("GENERATED RADIOLOGY REPORT")
    print("=" * 80)
    print(response)
    print("=" * 80)
    
    print("\n" + "=" * 80)
    print("GROUND TRUTH (valid_1_a_1)")
    print("=" * 80)
    print("FINDINGS:")
    print("A few millimetric nonspecific nodules and mild recessions in right lung")
    print("=" * 80)

if __name__ == "__main__":
    main()

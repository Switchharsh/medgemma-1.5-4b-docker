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

def apply_window(hu_data, window_width, window_level):
    """
    Apply CT windowing to HU data (without normalization)
    
    Normalization to [-1, 1] should be done AFTER resizing
    
    Args:
        hu_data: CT data in Hounsfield Units
        window_width: Window width (WW)
        window_level: Window level (WL)
    
    Returns:
        Windowed data in [0, 255] uint8
    """
    lower = window_level - window_width / 2
    upper = window_level + window_width / 2
    windowed = np.clip(hu_data, lower, upper)
    # Normalize to [0, 255] for resizing
    normalized = ((windowed - lower) / (upper - lower) * 255).astype(np.uint8)
    return normalized

def preprocess_ct_for_medgemma(nifti_path, use_all_slices=True):
    """
    Preprocess CT scan for MedGemma 1.5 4B using multi-window approach
    
    MedGemma uses 3-channel RGB images with different window settings:
    - Channel 0 (Red): Bone and lung window (WW: 2250, WL: -100)
    - Channel 1 (Green): Soft tissue window (WW: 350, WL: 40)
    - Channel 2 (Blue): Brain window (WW: 80, WL: 40)
    
    All pixel values normalized to [-1, 1] as per MedGemma spec (Section 2.2.1)
    
    Args:
        nifti_path: Path to NIfTI CT scan
        use_all_slices: If True, processes all slices; if False, uses 32 evenly-spaced
    
    Returns:
        List of PIL Images (RGB, 896x896, converted from [-1,1] to [0,255])
    """
    print(f"Loading CT scan from: {nifti_path}")
    
    # Load NIfTI file
    nifti = nib.load(nifti_path)
    data = nifti.get_fdata()
    print(f"Original CT shape: {data.shape}")
    print(f"Raw data range: [{data.min():.1f}, {data.max():.1f}]")
    
    # Auto-detect if data is already in HU or needs conversion
    if data.min() >= 0 and data.max() > 2000:
        # Data appears to be in scanner units [0, 4095] - needs conversion
        print("Detected scanner units [0, 4095] - converting to HU...")
        hu_data = (data / 4095.0) * 2000 - 1000
    else:
        # Data already appears to be in HU units
        print("Data appears to be in HU units already - no conversion needed")
        hu_data = data
    
    # Clip to [-1000, 1000] as per CT-RATE paper (Section 2.1.2)
    hu_data = np.clip(hu_data, -1000, 1000)
    print(f"HU range after clipping: [{hu_data.min():.1f}, {hu_data.max():.1f}]")
    
    # Process ALL slices or subsample
    D = hu_data.shape[2]
    if use_all_slices:
        slice_indices = np.arange(D)
        print(f"Processing ALL {D} slices (complete volumetric data)")
    else:
        slice_indices = np.linspace(0, D - 1, 32, dtype=int)
        print(f"Processing 32 evenly-spaced slices from {D} total")
    
    # Extract slices and convert to multi-window RGB
    images = []
    from scipy.ndimage import zoom
    
    for i, idx in enumerate(slice_indices):
        slice_hu = hu_data[:, :, idx]
        
        # Apply three different window settings (MedGemma approach)
        # Returns values in [0, 255] uint8 for resizing
        # Channel 0 (Red): Bone and lung window
        bone_lung = apply_window(slice_hu, window_width=2250, window_level=-100)
        # Channel 1 (Green): Soft tissue window
        soft_tissue = apply_window(slice_hu, window_width=350, window_level=40)
        # Channel 2 (Blue): Brain window
        brain = apply_window(slice_hu, window_width=80, window_level=40)
        
        # Stack into RGB image (values in [0, 255] uint8)
        rgb_slice = np.stack([bone_lung, soft_tissue, brain], axis=-1)
        
        # Resize to 896x896 BEFORE normalization (correct order)
        pil_img = Image.fromarray(rgb_slice, mode='RGB')
        resized_pil = pil_img.resize((896, 896), Image.Resampling.LANCZOS)
        
        # Processor will handle normalization to [-1, 1] for model input
        images.append(resized_pil)
        
        # Progress indicator
        if (i + 1) % 50 == 0 or (i + 1) == len(slice_indices):
            print(f"Processed {i + 1}/{len(slice_indices)} slices with multi-window RGB...")
    
    print(f"✓ Preprocessed {len(images)} slices to 896×896 RGB (3-window)")
    print(f"  Windows: Bone/Lung (R), Soft Tissue (G), Brain (B)")
    print(f"  Windowed to [0, 255], resized, processor will normalize to [-1, 1]")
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
    # content.append({
    #     "type": "text", 
    #     "text": f"These are {len(ct_images)} sequential axial slices from a complete chest CT scan, ordered from superior to inferior. Generate a comprehensive radiology report with FINDINGS and IMPRESSION sections in German"
    # })
    
    # Prompt for comprehensive report
    prompt_text = f"Clinical indication: Evaluation of chest CT findings:"

    content = []
    for img in ct_images:
        content.append({"type": "image", "image": img})
    content.append({"type": "text", "text": prompt_text})
    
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

if __name__ == "__main__":
    main()

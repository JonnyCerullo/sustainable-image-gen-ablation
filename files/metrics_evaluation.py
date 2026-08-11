"""
Metrics Evaluation Module
Calculate quality metrics for ablation study
Metrics: LPIPS, CLIP Score, CLIP-IQA, Anomaly Score
"""

import torch
import lpips
from PIL import Image
import numpy as np
import os
import glob
import json
from typing import List, Dict, Tuple
from torchvision import transforms
from torchmetrics.multimodal import CLIPImageQualityAssessment
from torchmetrics.multimodal.clip_score import CLIPScore
from transformers import AutoTokenizer

from config import CONFIGURATIONS, STORY_RANGE, OUTPUT_BASE_PATH, get_output_dir


# ============================================
# METRICS CONFIGURATION
# ============================================

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# LPIPS model
loss_fn_alex = lpips.LPIPS(net='alex').to(device)

# CLIP-IQA prompts
IQA_PROMPTS = ('quality', 'sharpness')

# Anomaly detection prompts (same as original work)
ANOMALY_PROMPTS = (
    'a cat', 
    'a tabby cat',  
    'an unexpected character',
    'a cat that should not be there',
    'text, watermark, low quality',
    'cat faces in the image',
    'characters with cat features',
    'characters that look like cats',
    'characters with feline traits',
    'characters with cat ears',
    'visible text',             
    'text on image',            
    'watermark',                
    'copyright notice',         
    'words on the screen',     
    'handwritten text',         
    'caption or label',         
    'letters or numbers'
)

# Initialize CLIP models
clip_iqa_metric = CLIPImageQualityAssessment(
    model_name_or_path='openai/clip-vit-base-patch32',
    data_range=255.0,
    prompts=IQA_PROMPTS
).to(device)

clip_score_metric = CLIPScore(
    model_name_or_path="openai/clip-vit-base-patch32"
).to(device)

CLIP_TOKENIZER = AutoTokenizer.from_pretrained("openai/clip-vit-base-patch32")


# ============================================
# IMAGE LOADING
# ============================================

def load_and_preprocess_image(path: str, size: int = 224) -> torch.Tensor:
    """
    Load image and convert to tensor in [0, 255] range
    
    Args:
        path: Path to image file
        size: Target size (will resize to size x size)
        
    Returns:
        Image tensor (C, H, W) in range [0, 255]
    """
    img = Image.open(path).convert("RGB")
    transform = transforms.Compose([
        transforms.Resize((size, size), interpolation=Image.BICUBIC),
        transforms.ToTensor(),
    ])
    tensor = transform(img).mul(255.0).to(device, dtype=torch.float32)
    return tensor


# ============================================
# METRIC FUNCTIONS
# ============================================

def calculate_lpips_distance(image_tensor_1: torch.Tensor, image_tensor_2: torch.Tensor) -> float:
    """
    Calculate LPIPS perceptual distance between two images
    Lower values = more similar
    
    Args:
        image_tensor_1: First image tensor [0, 255]
        image_tensor_2: Second image tensor [0, 255]
        
    Returns:
        LPIPS distance (lower = more similar)
    """
    # Convert to [-1, 1] range (required by LPIPS)
    img1 = (image_tensor_1 / 127.5) - 1.0
    img2 = (image_tensor_2 / 127.5) - 1.0
    
    # Add batch dimension
    img1 = img1.unsqueeze(0).to(device, dtype=torch.float32)
    img2 = img2.unsqueeze(0).to(device, dtype=torch.float32)
    
    with torch.no_grad():
        lpips_dist = loss_fn_alex(img1, img2)
    
    return float(lpips_dist.squeeze().cpu().item())


def calculate_clip_score(image_tensor: torch.Tensor, caption: str) -> float:
    """
    Calculate CLIP score (text-image alignment)
    Higher values = better alignment
    
    Args:
        image_tensor: Image tensor [0, 255]
        caption: Text caption describing image
        
    Returns:
        CLIP score (higher = better)
    """
    # Truncate caption to 77 tokens (CLIP limit)
    tokenized_output = CLIP_TOKENIZER.encode_plus(
        caption,
        max_length=77,
        truncation=True,
        return_tensors='pt'
    )
    input_ids = tokenized_output['input_ids'][0]
    truncated_caption = CLIP_TOKENIZER.decode(input_ids, skip_special_tokens=True)
    
    # Calculate score
    image_input = image_tensor.unsqueeze(0).to(device)
    with torch.no_grad():
        score = clip_score_metric(image_input, [truncated_caption])
    
    return float(score.cpu().item())


def calculate_clip_iqa(images_tensor: torch.Tensor) -> Dict[str, np.ndarray]:
    """
    Calculate CLIP-IQA quality scores
    
    Args:
        images_tensor: Batch of image tensors [0, 255] (B, C, H, W)  ->  (Batch, Channels, Height, Width)
        
    Returns:
        Dictionary mapping prompt names to score arrays
    """
    with torch.no_grad():
        scores = clip_iqa_metric(images_tensor)
    
    return {k: v.cpu().numpy() for k, v in scores.items()}


def calculate_anomaly_clip_score(image_tensor: torch.Tensor, anomaly_prompts: Tuple[str]) -> float:
    """
    Calculate anomaly score (how well image matches unwanted prompts)
    Higher values = more likely to contain anomalies
    
    Args:
        image_tensor: Image tensor [0, 255]
        anomaly_prompts: Tuple of unwanted prompts
        
    Returns:
        Average anomaly score (higher = worse)
    """
    total_score = 0.0
    
    for prompt in anomaly_prompts:
        score = calculate_clip_score(image_tensor, prompt)
        total_score += score
    
    avg_anomaly_score = total_score / len(anomaly_prompts)
    return avg_anomaly_score


# ============================================
# SCENE METRICS EVALUATION
# ============================================

def evaluate_story_scenes(
    config_id: int,
    story_number: int,
    verbose: bool = True
) -> Dict:
    """
    Evaluate all scenes of a story for a given configuration
    
    Args:
        config_id: Configuration ID
        story_number: Story number
        verbose: Print progress
        
    Returns:
        Dictionary with metrics for all scenes
    """
    # Get config
    config = next(cfg for cfg in CONFIGURATIONS if cfg.config_id == config_id)
    
    # Get output directory
    output_dir = get_output_dir(config, story_number)
    
    # Find scene images
    scene_images = sorted(glob.glob(os.path.join(output_dir, "scene_*.png")))
    
    if not scene_images:
        if verbose:
            print(f"No scene images found in {output_dir}")
        return None
    
    if verbose:
        print(f"Evaluating {len(scene_images)} scenes for Config {config_id}, Story {story_number:02d}...")
    
    # Load metadata to get prompts
    metadata_path = os.path.join(output_dir, "metadata.json")
    prompts = []
    
    if os.path.exists(metadata_path):
        with open(metadata_path, 'r') as f:
            metadata = json.load(f)
            prompts = []
            for scene in metadata['scenes']:
                # Try new format first, fallback to old
                prompt = scene.get('narrative_original') or scene.get('narrative_sentence', '')
                prompts.append(prompt)
    else:
        # Fallback: use dummy prompts
        prompts = [f"Scene {i+1}" for i in range(len(scene_images))]
    
    # Load all images
    tensors = []
    for img_path in scene_images:
        try:
            tensor = load_and_preprocess_image(img_path)
            tensors.append(tensor)
        except Exception as e:
            if verbose:
                print(f"Error loading {img_path}: {e}")
            continue
    
    if len(tensors) != len(scene_images):
        if verbose:
            print(f"Only loaded {len(tensors)}/{len(scene_images)} images")
    
    # Reference image (first scene)
    ref_tensor = tensors[0]
    
    # Calculate metrics for each scene
    scene_metrics = []
    
    for i, tensor in enumerate(tensors):
        scene_num = i + 1
        
        # LPIPS (visual similarity to first scene)
        lpips_val = 0.0 if i == 0 else calculate_lpips_distance(tensor, ref_tensor)
        
        # CLIP Score (text-image alignment)
        prompt = prompts[i] if i < len(prompts) else f"Scene {scene_num}"
        clip_val = calculate_clip_score(tensor, prompt)
        
        # Anomaly Score
        anomaly_val = calculate_anomaly_clip_score(tensor, ANOMALY_PROMPTS)
        
        scene_metrics.append({
            'scene_number': scene_num,
            'lpips': lpips_val,
            'clip_score': clip_val,
            'anomaly_score': anomaly_val
        })
    
    # CLIP-IQA (batch evaluation)
    batch_tensor = torch.stack(tensors)
    clip_iqa_scores = calculate_clip_iqa(batch_tensor)
    
    # Add CLIP-IQA to scene metrics
    for i, scene_metric in enumerate(scene_metrics):
        for prompt_key in IQA_PROMPTS:
            scene_metric[f'clip_iqa_{prompt_key}'] = float(clip_iqa_scores[prompt_key][i])
    
    # Calculate averages (excluding first scene for LPIPS)
    i2i_lpips_values = [m['lpips'] for m in scene_metrics[1:]]
    avg_lpips = np.mean(i2i_lpips_values) if i2i_lpips_values else 0.0
    
    avg_clip = np.mean([m['clip_score'] for m in scene_metrics])
    avg_anomaly = np.mean([m['anomaly_score'] for m in scene_metrics])
    avg_iqa = {f'clip_iqa_{k}': np.mean([m[f'clip_iqa_{k}'] for m in scene_metrics]) for k in IQA_PROMPTS}
    
    results = {
        'config_id': config_id,
        'config_name': config.name,
        'story_number': story_number,
        'num_scenes': len(scene_metrics),
        'scene_metrics': scene_metrics,
        'averages': {
            'lpips': float(avg_lpips),
            'clip_score': float(avg_clip),
            'anomaly_score': float(avg_anomaly),
            **{k: float(v) for k, v in avg_iqa.items()}
        }
    }
    
    if verbose:
        print(f" Avg LPIPS: {avg_lpips:.4f} | CLIP: {avg_clip:.2f} | Anomaly: {avg_anomaly:.2f}")
    
    return results


def evaluate_config(config_id: int, story_numbers: List[int] = None, verbose: bool = True) -> List[Dict]:
    """
    Evaluate all stories for a given configuration
    
    Args:
        config_id: Configuration ID
        story_numbers: List of story numbers (None = all in STORY_RANGE)
        verbose: Print progress
        
    Returns:
        List of evaluation results for each story
    """
    if story_numbers is None:
        story_numbers = list(STORY_RANGE)
    
    config = next(cfg for cfg in CONFIGURATIONS if cfg.config_id == config_id)
    
    if verbose:
        print(f"\nEVALUATING CONFIG {config_id}: {config.name}")
    
    results = []
    
    for story_num in story_numbers:
        result = evaluate_story_scenes(config_id, story_num, verbose=verbose)
        if result is not None:
            results.append(result)
    
    # Save config-level results
    config_output_path = os.path.join(OUTPUT_BASE_PATH, f"config_{config_id}_{config.name}", "metrics_results.json")
    os.makedirs(os.path.dirname(config_output_path), exist_ok=True)
    
    with open(config_output_path, 'w') as f:
        json.dump(results, f, indent=2)
    
    if verbose:
        print(f"\nConfig {config_id} evaluated: {len(results)} stories")
        print(f" Results saved: {config_output_path}")
    
    return results


def evaluate_all_configs(verbose: bool = True) -> Dict[int, List[Dict]]:
    """
    Evaluate all configurations
    
    Returns:
        Dictionary mapping config_id to list of story results
    """
    print("\nEVALUATING ALL CONFIGURATIONS")
    
    all_results = {}
    
    for config in CONFIGURATIONS:
        try:
            results = evaluate_config(config.config_id, verbose=verbose)
            all_results[config.config_id] = results
        except Exception as e:
            print(f"Error evaluating config {config.config_id}: {e}")
            import traceback
            traceback.print_exc()
    
    print("\nEVALUATION COMPLETE\n")
    
    return all_results


# ============================================
# MAIN
# ============================================

if __name__ == "__main__":
    print("Metrics Evaluation Module")
    print("="*80)
    print("This module evaluates quality metrics for generated images.")
    print("\nUsage:")
    print(" from metrics_evaluation import evaluate_all_configs")
    print(" results = evaluate_all_configs()")

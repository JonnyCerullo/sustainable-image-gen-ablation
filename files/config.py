"""
Configuration file for Ablation Study on Sequential Image Generation
6 configurations to isolate component contributions
"""

import os
from dataclasses import dataclass
from typing import List, Dict

# ============================================
# EXPERIMENTAL CONFIGURATIONS (6 total)
# ============================================

@dataclass
class PipelineConfig:
    """Configuration for a single experimental pipeline"""
    name: str
    config_id: int
    use_style_tokens: bool
    use_i2i: bool
    use_llm_prompt: bool
    use_story_rewrite: bool
    description: str

# Define all 6 configurations
CONFIGURATIONS = [
    PipelineConfig(
        name="Baseline",
        config_id=1,
        use_style_tokens=False,
        use_i2i=False,
        use_llm_prompt=False,
        use_story_rewrite=False,
        description="Control - raw narrative sentences, T2I only"
    ),
    PipelineConfig(
        name="Only_Style",
        config_id=2,
        use_style_tokens=True,
        use_i2i=False,
        use_llm_prompt=False,
        use_story_rewrite=False,
        description="Manual style tokens only"
    ),
    PipelineConfig(
        name="Only_I2I",
        config_id=3,
        use_style_tokens=False,
        use_i2i=True,
        use_llm_prompt=False,
        use_story_rewrite=False,
        description="Image-to-Image for sequence consistency"
    ),
    PipelineConfig(
        name="Only_LLM",
        config_id=4,
        use_style_tokens=False,
        use_i2i=False,
        use_llm_prompt=True,
        use_story_rewrite=False,
        description="LLM prompt enhancement only"
    ),
    PipelineConfig(
        name="Pipeline_B",
        config_id=5,
        use_style_tokens=True,
        use_i2i=True,
        use_llm_prompt=True,
        use_story_rewrite=False,
        description="Assisted: Style + I2I + LLM prompting"
    ),
    PipelineConfig(
        name="Pipeline_C",
        config_id=6,
        use_style_tokens=True,
        use_i2i=True,
        use_llm_prompt=True,
        use_story_rewrite=True,
        description="Extended: Full pipeline with story rewriting"
    ),
]

# ============================================
# PATHS & DIRECTORIES
# ============================================

# Base directories (adjust these for your setup)
STORY_BASE_PATH = "/content/stories_texts"  # Where .txt story files are located
OUTPUT_BASE_PATH = "/content/drive/MyDrive/ColabNotebooks/Industry/outputs"  # Where all results will be saved
EMISSIONS_LOG_PATH = "/content/drive/MyDrive/ColabNotebooks/Industry/emissions_logs"  # CodeCarbon logs

# Create necessary directories
os.makedirs(OUTPUT_BASE_PATH, exist_ok=True)
os.makedirs(EMISSIONS_LOG_PATH, exist_ok=True)

# ============================================
# MODEL SETTINGS (SDXL)
# ============================================

SDXL_MODEL_ID = "stabilityai/stable-diffusion-xl-base-1.0"
SDXL_DTYPE = "fp16"  # float16 for memory efficiency

# Generation parameters
NUM_INFERENCE_STEPS = 25  # Good balance speed/quality
GUIDANCE_SCALE = 7.5
IMAGE_HEIGHT = 1024
IMAGE_WIDTH = 1024
I2I_STRENGTH = 0.6  # For img2img mode (how much to change from input)

# ============================================
# LLAMA LLM SETTINGS
# ============================================

LLAMA_MODEL = "Meta-Llama-3-8B-Instruct"  # Local inference
LLAMA_TEMPERATURE = 0.7
LLAMA_MAX_TOKENS = 150

# ============================================
# STYLE TOKENS (for generic target)
# ============================================

STYLE_TOKENS = [
    "cinematic lighting",
    "ultra-detailed",
    "8k",
    "photorealistic",
    "high detail",
    "sharp focus",
    "fantasy art style",
    "coherent style with previous images"
]

# ============================================
# NEGATIVE PROMPT (same as original work)
# ============================================

NEGATIVE_PROMPT_GLOBAL = (
    "text, writing, words, signature, watermark, logo, cropped, blurry, "
    "distorted, low quality, worst quality, low resolution, noise, jpeg artifacts, "
    "grain, ugly, oversaturated, disfigured, deformed, mutation, extra limbs, "
    "missing limbs, weird eyes, multiple wizards, duplicate person, inconsistent character, "
    "changing body position, changing face, poorly drawn face, bad anatomy, malformed, "
    "out of frame, extra fingers, too many hands, tiling, cartoon, sketch, painting, "
    "illustration, drawing, plastic, toy, figurine, sculpture, fake, artificial, "
    "dry skin, dull water, flat light, monochrome, bad blending, artifacts, visual noise"
)

# ============================================
# DATASET CONFIGURATION
# ============================================

# Which stories to process (15 stories subset)
STORY_RANGE = range(1, 16)  # Stories 01.txt to 15.txt

# Expected scenes per story
SCENES_PER_STORY = 5

# Total images to generate
TOTAL_IMAGES = len(STORY_RANGE) * SCENES_PER_STORY * len(CONFIGURATIONS)  # 15*5*6 = 450

# ============================================
# CODECARBON SETTINGS
# ============================================

CODECARBON_PROJECT_NAME = "ablation_study_sdxl"
CODECARBON_SAVE_TO_FILE = True
CODECARBON_LOG_LEVEL = "error"  # Minimize console spam

# ============================================
# UTILITY FUNCTIONS
# ============================================

def get_config_by_id(config_id: int) -> PipelineConfig:
    """Get configuration by ID"""
    for cfg in CONFIGURATIONS:
        if cfg.config_id == config_id:
            return cfg
    raise ValueError(f"Config ID {config_id} not found")

def get_config_by_name(name: str) -> PipelineConfig:
    """Get configuration by name"""
    for cfg in CONFIGURATIONS:
        if cfg.name == name:
            return cfg
    raise ValueError(f"Config name '{name}' not found")

def get_story_path(story_number: int) -> str:
    """Get path to story text file"""
    filename = f"{story_number:02d}.txt"
    return os.path.join(STORY_BASE_PATH, filename)

def get_output_dir(config: PipelineConfig, story_number: int) -> str:
    """Get output directory for a specific config and story"""
    dirname = f"config_{config.config_id}_{config.name}/story_{story_number:02d}"
    path = os.path.join(OUTPUT_BASE_PATH, dirname)
    os.makedirs(path, exist_ok=True)
    return path

def get_emissions_log_path(config: PipelineConfig, story_number: int, scene_number: int) -> str:
    """Get directory path for emissions logs (where CodeCarbon will save emissions.csv)"""
    dirname = f"config{config.config_id}_story{story_number:02d}_scene{scene_number}"
    path = os.path.join(EMISSIONS_LOG_PATH, dirname)
    os.makedirs(path, exist_ok=True)  # Create directory
    return path

# ============================================
# SUMMARY
# ============================================

def print_config_summary():
    """Print summary of all configurations"""
    print("\nABLATION STUDY CONFIGURATIONS")
    for cfg in CONFIGURATIONS:
        print(f"\n[Config {cfg.config_id}] {cfg.name}")
        print(f"  Description: {cfg.description}")
        print(f"  Style Tokens: {'Yes' if cfg.use_style_tokens else 'NO'}")
        print(f"  I2I Mode:     {'Yes' if cfg.use_i2i else 'NO'}")
        print(f"  LLM Prompt:   {'Yes' if cfg.use_llm_prompt else 'NO'}")
        print(f"  Story Rewrite:{'Yes' if cfg.use_story_rewrite else 'NO'}")
    
    print(f"\nDATASET INFO")
    print(f"Stories to process: {len(STORY_RANGE)} (stories {min(STORY_RANGE):02d}-{max(STORY_RANGE):02d})")
    print(f"Scenes per story: {SCENES_PER_STORY}")
    print(f"Configurations: {len(CONFIGURATIONS)}")
    print(f"TOTAL IMAGES TO GENERATE: {TOTAL_IMAGES}")
    print(f"\nEstimated time (30s/image): ~{TOTAL_IMAGES * 30 / 3600:.1f} hours\n")

if __name__ == "__main__":
    print_config_summary()

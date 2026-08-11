"""
Main Pipeline Orchestrator with Environmental Tracking
Coordinates SDXL generation, Llama LLM, and CodeCarbon tracking
"""

import os
import time
import json
from typing import List, Dict, Optional, Tuple
from PIL import Image
from codecarbon import EmissionsTracker
from dataclasses import asdict

from config import (
    PipelineConfig, 
    NEGATIVE_PROMPT_GLOBAL,
    NUM_INFERENCE_STEPS,
    GUIDANCE_SCALE,
    IMAGE_HEIGHT,
    IMAGE_WIDTH,
    I2I_STRENGTH,
    STYLE_TOKENS,
    get_output_dir,
    get_emissions_log_path,
    CODECARBON_LOG_LEVEL
)
from sdxl_generator import SDXLGenerator
from llama_helper import LlamaHelper
apply_style_tokens_manual = LlamaHelper.apply_style_tokens_manual


class GenerationResult:
    """Container for generation results with metadata"""
    
    def __init__(
        self,
        config: PipelineConfig,
        story_number: int,
        scene_number: int,
        image: Image.Image,
        prompt_used: str,
        generation_time: float,
        co2_emissions: float,
        mode: str,  # "t2i" or "i2i"
        narrative_sentence: str,
        prompt_enhanced: Optional[str] = None,
        narrative_rewritten: Optional[str] = None
    ):
        self.config = config
        self.story_number = story_number
        self.scene_number = scene_number
        self.image = image
        self.prompt_used = prompt_used
        self.generation_time = generation_time
        self.co2_emissions = co2_emissions
        self.mode = mode
        self.narrative_sentence = narrative_sentence
        self.prompt_enhanced = prompt_enhanced
        self.narrative_rewritten = narrative_rewritten
    
    def save_image(self, output_dir: str) -> str:
        """Save image to disk and return filepath"""
        filename = f"scene_{self.scene_number:02d}.png"
        filepath = os.path.join(output_dir, filename)
        self.image.save(filepath, format="PNG", optimize=True)
        return filepath
    
    def to_dict(self) -> dict:
        """Convert to dictionary (for JSON serialization)"""
        result = {
            "config_id": self.config.config_id,
            "config_name": self.config.name,
            "story_number": self.story_number,
            "scene_number": self.scene_number,
            "narrative_original": self.narrative_sentence,
            "prompt_final": self.prompt_used,
            "generation_time_seconds": round(self.generation_time, 3),
            "co2_emissions_kg": round(self.co2_emissions, 8),
            "mode": self.mode,
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")
        }
        
        if self.narrative_rewritten:
            result["narrative_rewritten"] = self.narrative_rewritten
        if self.prompt_enhanced:
            result["prompt_enhanced"] = self.prompt_enhanced
        
        return result


class PipelineOrchestrator:
    """
    Main orchestrator for ablation study pipeline
    Handles configuration-specific logic and tracks environmental impact
    """
    
    def __init__(
        self,
        sdxl_generator: SDXLGenerator,
        llama_helper: Optional[LlamaHelper] = None,
        verbose: bool = True
    ):
        """
        Initialize orchestrator
        
        Args:
            sdxl_generator: Initialized SDXL generator
            llama_helper: Optional Llama helper (required for LLM-enabled configs)
            verbose: Print progress messages
        """
        self.sdxl = sdxl_generator
        self.llama = llama_helper
        self.verbose = verbose
        
        # Validate Llama availability
        self.llama_available = llama_helper is not None
        
        if self.verbose:
            print("Pipeline Orchestrator initialized")
            if self.llama_available:
                print("Llama LLM available")
            else:
                print("Llama LLM not available (LLM-enabled configs will fail)")
    
    def _log(self, message: str):
        """Print message if verbose mode is enabled"""
        if self.verbose:
            print(message)
    
    def _prepare_prompt(
        self,
        config: PipelineConfig,
        narrative_sentence: str,
        previous_context: str = ""
    ) -> Tuple[str, Optional[str]]:
        """
        Prepare final prompt based on configuration
        
        Args:
            config: Pipeline configuration
            narrative_sentence: Original narrative sentence
            previous_context: Context from previous scenes
            
        Returns:
            Final prompt ready for SDXL
        """
        
        # Case 1: Baseline (no modifications)
        if not config.use_style_tokens and not config.use_llm_prompt:
            return narrative_sentence, None
        
        # Case 2: Only style tokens (manual)
        if config.use_style_tokens and not config.use_llm_prompt:
            return apply_style_tokens_manual(narrative_sentence, STYLE_TOKENS), None
        
        # Case 3: LLM enhancement
        if config.use_llm_prompt:
            if not self.llama_available:
                raise RuntimeError(f"Config {config.name} requires LLama but it's not available")
            
            style_tokens = STYLE_TOKENS if config.use_style_tokens else None
            
            enhanced = self.llama.enhance_prompt(
                narrative_sentence=narrative_sentence,
                previous_context=previous_context,
                style_tokens=style_tokens
            )
            
            return enhanced, enhanced
        
        # Fallback (should not reach here)
        return narrative_sentence, None
    
    def generate_single_scene(
        self,
        config: PipelineConfig,
        story_number: int,
        scene_number: int,
        narrative_sentence: str,
        previous_image: Optional[Image.Image] = None,
        previous_context: str = ""
    ) -> GenerationResult:
        """
        Generate a single scene with environmental tracking
        
        Args:
            config: Pipeline configuration
            story_number: Story ID
            scene_number: Scene ID (1-indexed)
            narrative_sentence: Scene description
            previous_image: Previous scene image (for I2I mode)
            previous_context: Context from previous scenes
            
        Returns:
            GenerationResult object
        """
        
        self._log(f"\nStory {story_number:02d} | Scene {scene_number} | Config: {config.name}")
        self._log(f"Narrative: {narrative_sentence[:80]}...")
        
        # Determine generation mode
        use_i2i = config.use_i2i and previous_image is not None and scene_number > 1
        mode = "i2i" if use_i2i else "t2i"
        
        self._log(f"Mode: {mode.upper()}")

        import os
        # Get emissions log path from config (points to Google Drive)
        emissions_dir = get_emissions_log_path(config, story_number, scene_number)
        os.makedirs(emissions_dir, exist_ok=True)
        
        # Initialize emissions tracker
        tracker = EmissionsTracker(
            project_name=f"config{config.config_id}_story{story_number:02d}_scene{scene_number}",
            output_dir=emissions_dir,
            save_to_file=True,
            log_level=CODECARBON_LOG_LEVEL,
            on_csv_write="append"
        )
        
        # Start tracking
        tracker.start()
        start_time = time.time()

        # Prepare prompt
        prompt, prompt_enhanced = self._prepare_prompt(config, narrative_sentence, previous_context)
        self._log(f"Prompt: {prompt[:100]}...")
        
        # Generate image
        try:
            if mode == "t2i":
                image = self.sdxl.generate_t2i(
                    prompt=prompt,
                    negative_prompt=NEGATIVE_PROMPT_GLOBAL,
                    num_inference_steps=NUM_INFERENCE_STEPS,
                    guidance_scale=GUIDANCE_SCALE,
                    height=IMAGE_HEIGHT,
                    width=IMAGE_WIDTH
                )
            else:  # i2i
                image = self.sdxl.generate_i2i(
                    prompt=prompt,
                    init_image=previous_image,
                    negative_prompt=NEGATIVE_PROMPT_GLOBAL,
                    num_inference_steps=NUM_INFERENCE_STEPS,
                    guidance_scale=GUIDANCE_SCALE,
                    strength=I2I_STRENGTH
                )
        
        except Exception as e:
            tracker.stop()
            raise RuntimeError(f"SDXL generation failed: {e}")
        
        # Stop tracking
        generation_time = time.time() - start_time
        emissions = tracker.stop()
        
        # Handle case where emissions might be None or 0
        if emissions is None or emissions == 0:
            self._log("Warning: Emissions tracking returned 0 or None")
            emissions = 0.0
        
        self._log(f"Generated in {generation_time:.1f}s | CO2: {emissions:.6f} kg")
        
        # Create result object
        result = GenerationResult(
            config=config,
            story_number=story_number,
            scene_number=scene_number,
            image=image,
            prompt_used=prompt,
            generation_time=generation_time,
            co2_emissions=emissions,
            mode=mode,
            narrative_sentence=narrative_sentence,
            prompt_enhanced=prompt_enhanced,
            narrative_rewritten=None
        )
        
        return result
    
    def process_story(
        self,
        config: PipelineConfig,
        story_number: int,
        narrative_scenes: List[str],
        original_scenes: Optional[List[str]] = None,
        rewrite_time: float = 0.0,
        rewrite_co2: float = 0.0
    ) -> List[GenerationResult]:
        """
        Process entire story (all scenes) for a given configuration
        
        Args:
            config: Pipeline configuration
            story_number: Story ID
            narrative_scenes: List of narrative sentences (one per scene)
            
        Returns:
            List of GenerationResult objects
        """
        
        self._log(f"\nPROCESSING STORY {story_number:02d} | Config: {config.name}")
        self._log(f"Scenes: {len(narrative_scenes)}")
        
        # Get output directory
        output_dir = get_output_dir(config, story_number)
        
        results = []
        previous_image = None
        previous_context = ""
        
        # Process each scene
        for scene_idx, narrative_sentence in enumerate(narrative_scenes):
            scene_number = scene_idx + 1
            
            # Generate scene
            result = self.generate_single_scene(
                config=config,
                story_number=story_number,
                scene_number=scene_number,
                narrative_sentence=narrative_sentence,
                previous_image=previous_image,
                previous_context=previous_context
            )

            # Track rewrite if applicable
            if original_scenes and config.use_story_rewrite:
                result.narrative_rewritten = narrative_sentence
                if scene_idx < len(original_scenes):
                    result.narrative_sentence = original_scenes[scene_idx]
                        
            # Save image
            image_path = result.save_image(output_dir)
            self._log(f"Saved: {image_path}")
            
            # Update context for next scene
            previous_image = result.image
            previous_context += f"; Scene {scene_number}: {result.prompt_used[:80]}"
            
            results.append(result)
        
        # Save metadata JSON
        metadata_path = os.path.join(output_dir, "metadata.json")
        metadata = {
            "config": asdict(config),
            "story_number": story_number,
            "total_scenes": len(results),
            "scenes": [r.to_dict() for r in results],
            "rewrite_time_seconds": round(rewrite_time, 3),
            "rewrite_co2_kg": round(rewrite_co2, 8),
            "total_time_seconds": round(sum(r.generation_time for r in results) + rewrite_time, 3),
            "total_co2_kg": round(sum(r.co2_emissions for r in results) + rewrite_co2, 8)
        }
        
        with open(metadata_path, 'w') as f:
            json.dump(metadata, f, indent=2)
        
        self._log(f"\nStory {story_number:02d} complete!")
        self._log(f" Total time: {metadata['total_time_seconds']:.1f}s")
        self._log(f" Total CO2: {metadata['total_co2_kg']:.6f} kg")
        self._log(f" Metadata: {metadata_path}")
        
        return results


# ============================================
# HELPER FUNCTIONS
# ============================================

def load_story_text(story_path: str) -> Tuple[str, List[str]]:
    """
    Load story from text file
    
    Args:
        story_path: Path to .txt file
        
    Returns:
        Tuple of (full_text, list_of_scenes)
    """
    try:
        with open(story_path, 'r', encoding='utf-8') as f:
            full_text = f.read()
        
        # Split by double newlines (paragraph breaks)
        scenes = [s.strip() for s in full_text.split('\n\n') if s.strip()]
        
        return full_text, scenes
    
    except FileNotFoundError:
        raise FileNotFoundError(f"Story file not found: {story_path}")
    except Exception as e:
        raise RuntimeError(f"Error loading story: {e}")


def prepare_story_for_config(
    config: PipelineConfig,
    full_story_text: str,
    original_scenes: List[str],
    llama_helper: Optional[LlamaHelper] = None,
    target_scenes: int = 5
) -> List[str]:
    """
    Prepare story scenes based on configuration
    
    Args:
        config: Pipeline configuration
        full_story_text: Full original story text
        original_scenes: Original scene split
        llama_helper: LLama helper (required if config uses story rewriting)
        target_scenes: Target number of scenes
        
    Returns:
        List of prepared scenes ready for generation
    """
    
    # If story rewriting is enabled, use Llama to rewrite
    if config.use_story_rewrite:
        if llama_helper is None:
            raise RuntimeError(f"Config {config.name} requires Llama for story rewriting")
        
        print(f"Rewriting story with Llama...")
        scenes = llama_helper.rewrite_story(full_story_text, target_scenes=target_scenes)
        return scenes
    
    # Otherwise, use original scenes (trim or pad to target)
    if len(original_scenes) == target_scenes:
        return original_scenes
    elif len(original_scenes) > target_scenes:
        print(f"Story has {len(original_scenes)} scenes, using first {target_scenes}")
        return original_scenes[:target_scenes]
    else:
        print(f"Story has only {len(original_scenes)} scenes, expected {target_scenes}")
        return original_scenes


if __name__ == "__main__":
    print("This is a module file. Use main.py to run the pipeline.")

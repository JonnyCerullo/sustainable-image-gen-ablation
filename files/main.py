"""
Main Execution Script for Ablation Study
Run this in Google Colab to generate all 450 images with environmental tracking
"""

import os
import sys
import time
import json
from datetime import datetime
import torch

# Import our modules
from config import (
    CONFIGURATIONS,
    STORY_RANGE,
    SCENES_PER_STORY,
    get_story_path,
    print_config_summary,
    OUTPUT_BASE_PATH,
    get_emissions_log_path,
    CODECARBON_LOG_LEVEL
)
from sdxl_generator import SDXLGenerator
from llama_helper import LlamaHelper
from pipeline_orchestrator import (
    PipelineOrchestrator,
    load_story_text,
    prepare_story_for_config
)


def verify_environment():
    """Verify that GPU and dependencies are available"""
    print("\nENVIRONMENT VERIFICATION")
    
    # Check CUDA
    if not torch.cuda.is_available():
        print("ERROR: GPU not available!")
        print(" Go to: Runtime > Change runtime type > GPU")
        print(" Then restart this notebook.")
        raise SystemError("GPU required but not available")
    
    print(f"GPU available: {torch.cuda.get_device_name(0)}")
    print(f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    print(f"CUDA version: {torch.version.cuda}")
    
    # Check required packages
    required_packages = ['diffusers', 'transformers', 'codecarbon', 'llama_cpp']
    missing = []
    
    for pkg in required_packages:
        try:
            __import__(pkg.replace('-', '_'))
            print(f"{pkg} installed")
        except ImportError:
            missing.append(pkg)
            print(f"{pkg} missing")
    
    if missing:
        print(f"\nMissing packages: {missing}")
        print("Run: !pip install diffusers transformers codecarbon llama-cpp-python accelerate xformers")
        raise SystemError("Missing required packages")
    
    print("\n")


def get_llama_model_path():
    """Get Llama model path from Drive"""
    print("\nLLAMA MODEL PATH")
    
    # Try to load from saved file
    model_path_file = "/content/drive/MyDrive/ColabNotebooks/Industry/llama_model_path.txt"
    
    if os.path.exists(model_path_file):
        with open(model_path_file, 'r') as f:
            model_path = f.read().strip()
        
        if os.path.exists(model_path):
            print(f"Llama model found: {model_path}")
            return model_path
        else:
            print(f" Saved path invalid: {model_path}")
    
    # Manual input as fallback
    print("\nLlama model path not found!")
    print(" Please run STEP 1.5 (Llama Setup) first")
    print(" Or enter model path manually:")
    
    manual_path = input("Enter Llama model path (or press Enter to skip): ").strip()
    
    if manual_path and os.path.exists(manual_path):
        print(f"Using manual path: {manual_path}")
        return manual_path
    else:
        print("No valid model path. Configs 4, 5, 6 will be skipped.")
        return None


def initialize_components(llama_model_path=None):
    """Initialize SDXL and Llama components"""
    print("\nINITIALIZING COMPONENTS")
    
    # Initialize SDXL
    print("\n[1/2] Loading SDXL")
    sdxl = SDXLGenerator()
    
    # Initialize Llama (if model path provided)
    llama = None
    if llama_model_path:
        print("\n[2/2] Initializing Llama 3 8B (local)")
        try:
            llama = LlamaHelper(
                model_path=llama_model_path,
                temperature=0.7,
                verbose=True
            )
            print("Llama initialized successfully")
        except Exception as e:
            print(f"Llama initialization failed: {e}")
            print(" Configs 4, 5, 6 will be skipped.")
    else:
        print("\n[2/2] Llama skipped (no model path)")
    
    print("\n")
    
    return sdxl, llama


def run_experiment(
    configs_to_run=None,
    stories_to_process=None,
    sdxl_generator=None,
    llama_helper=None,
    dry_run=False
):
    """
    Run the complete ablation study experiment
    
    Args:
        configs_to_run: List of config IDs to run (None = all)
        stories_to_process: List of story numbers to process (None = all in STORY_RANGE)
        sdxl_generator: Initialized SDXL generator (will create if None)
        llama_helper: Initialized Llama helper (optional)
        dry_run: If True, only validate stories without generating images
    """
    
    # Use all configs if not specified
    if configs_to_run is None:
        configs_to_run = [cfg.config_id for cfg in CONFIGURATIONS]
    
    # Use all stories if not specified
    if stories_to_process is None:
        stories_to_process = list(STORY_RANGE)
    
    # Filter configs
    configs = [cfg for cfg in CONFIGURATIONS if cfg.config_id in configs_to_run]
    
    # Validate Llama requirement
    llama_required_configs = [cfg for cfg in configs if cfg.use_llm_prompt or cfg.use_story_rewrite]
    if llama_required_configs and llama_helper is None:
        print(f"\n WARNING: The following configs require Llama but no model was loaded:")
        for cfg in llama_required_configs:
            print(f" - Config {cfg.config_id}: {cfg.name}")
        
        user_input = input("\nSkip these configs and continue? (y/n): ")
        if user_input.lower() != 'y':
            print("Aborting.")
            return
        
        # Remove Llama-dependent configs
        configs = [cfg for cfg in configs if cfg not in llama_required_configs]
    
    if not configs:
        print("No valid configs to run!")
        return
    
    # Initialize components if not provided
    if sdxl_generator is None:
        sdxl_generator = SDXLGenerator()
    
    # Create orchestrator
    orchestrator = PipelineOrchestrator(
        sdxl_generator=sdxl_generator,
        llama_helper=llama_helper,
        verbose=True
    )
    
    # Print experiment plan
    total_images = len(configs) * len(stories_to_process) * SCENES_PER_STORY
    print("\nEXPERIMENT PLAN")
    print(f"Configurations: {len(configs)}")
    for cfg in configs:
        print(f"- Config {cfg.config_id}: {cfg.name}")
    print(f"\nStories: {len(stories_to_process)} (stories {min(stories_to_process):02d}-{max(stories_to_process):02d})")
    print(f"Scenes per story: {SCENES_PER_STORY}")
    print(f"\nTOTAL IMAGES: {total_images}")
    print(f" Estimated time: ~{total_images * 30 / 3600:.1f} hours (at 30s/image)")
    print(f" Dry run: {'YES' if dry_run else 'NO'}")
    
    if not dry_run:
        user_input = input("\nProceed with generation? (y/n): ")
        if user_input.lower() != 'y':
            print("Aborting.")
            return
    
    # Track overall progress
    experiment_start_time = time.time()
    total_results = []
    
    # Main loop: Config -> Story -> Scenes
    for config_idx, config in enumerate(configs, 1):
        print(f"\n\nCONFIG {config_idx}/{len(configs)}: {config.name}")
        
        config_results = []
        
        for story_idx, story_num in enumerate(stories_to_process, 1):
            try:
                print(f"\n--- Story {story_num:02d} ({story_idx}/{len(stories_to_process)}) ---")
                
                # Load story
                story_path = get_story_path(story_num)
                full_text, original_scenes = load_story_text(story_path)
                
                print(f"Loaded story: {len(original_scenes)} original scenes")

                # Track story rewriting if needed
                rewrite_co2 = 0.0
                rewrite_time = 0.0

                if config.use_story_rewrite and llama_helper:
                    from codecarbon import EmissionsTracker

                    rewrite_tracker = EmissionsTracker(
                        project_name=f"rewrite_story{story_num:02d}",
                        output_dir=get_emissions_log_path(config, story_num, 0),
                        save_to_file=True,
                        log_level=CODECARBON_LOG_LEVEL
                    )

                    rewrite_tracker.start()
                    rewrite_start = time.time()
                    print("Story rewriting...")

                    narrative_scenes = prepare_story_for_config(
                        config=config,
                        full_story_text=full_text,
                        original_scenes=original_scenes,
                        llama_helper=llama_helper,
                        target_scenes=SCENES_PER_STORY
                    )

                    rewrite_co2 = rewrite_tracker.stop()
                    rewrite_time = time.time() - rewrite_start
                    print(f"Rewriting CO2: {rewrite_co2:.6f} kg | Time: {rewrite_time:.1f}s")

                else:
                    narrative_scenes = prepare_story_for_config(
                        config=config,
                        full_story_text=full_text,
                        original_scenes=original_scenes,
                        llama_helper=llama_helper,
                        target_scenes=SCENES_PER_STORY
                    )
                
                print(f"Prepared {len(narrative_scenes)} scenes for generation")
                
                if dry_run:
                    print(" [DRY RUN] Skipping generation")
                    continue
                
                # Generate all scenes for this story
                story_results = orchestrator.process_story(
                    config=config,
                    story_number=story_num,
                    narrative_scenes=narrative_scenes,
                    original_scenes=original_scenes if config.use_story_rewrite else None,
                    rewrite_time=rewrite_time,
                    rewrite_co2=rewrite_co2
                )
                
                config_results.extend(story_results)
                
            except FileNotFoundError:
                print(f"Story {story_num:02d} not found, skipping")
                continue
            except Exception as e:
                print(f"Error processing story {story_num:02d}: {e}")
                import traceback
                traceback.print_exc()
                continue
        
        total_results.extend(config_results)
        
        # Config summary
        if not dry_run and config_results:
            config_time = sum(r.generation_time for r in config_results)
            config_co2 = sum(r.co2_emissions for r in config_results)
            
            # Read total rewrite from metadata
            config_dir = os.path.join(OUTPUT_BASE_PATH, f"config_{config.config_id}_{config.name}")
            rewrite_time_total = 0.0
            rewrite_co2_total = 0.0
            for story_num in stories_to_process:
                metadata_path = os.path.join(config_dir, f"story_{story_num:02d}", "metadata.json")
                if os.path.exists(metadata_path):
                    with open(metadata_path, 'r') as f:
                        meta = json.load(f)
                    rewrite_time_total += meta.get('rewrite_time_seconds', 0.0)
                    rewrite_co2_total += meta.get('rewrite_co2_kg', 0.0)

            print(f"\nCONFIG {config.name} COMPLETE")
            print(f" Images generated: {len(config_results)}")
            print(f" Generation time: {config_time:.1f}s ({config_time/60:.1f} min)")
            print(f" Rewrite time: {rewrite_time_total:.1f}s ({rewrite_time_total/60:.1f} min)")
            print(f" Total time: {(config_time + rewrite_time_total):.1f}s ({(config_time + rewrite_time_total)/60:.1f} min)")
            print(f" Generation CO2: {config_co2:.6f} kg")
            print(f" Rewrite CO2: {rewrite_co2_total:.6f} kg")
            print(f" Total CO2: {(config_co2 + rewrite_co2_total):.6f} kg")
    
    # Overall summary
    experiment_time = time.time() - experiment_start_time
    
    print("\n\nEXPERIMENT COMPLETE!")
    
    if not dry_run:
        total_co2 = sum(r.co2_emissions for r in total_results)
        print(f"Total images generated: {len(total_results)}")
        print(f" Total time: {experiment_time:.1f}s ({experiment_time/3600:.2f} hours)")
        print(f"Total CO2 emissions: {total_co2:.6f} kg")
        print(f"Average per image: {experiment_time/len(total_results):.1f}s, {total_co2/len(total_results):.8f} kg CO2")
        print(f"\n Results saved in: {OUTPUT_BASE_PATH}")
    else:
        print(" Dry run completed - no images generated\n")
        
    return total_results


def main():
    """Main entry point"""
    
    # Step 1: Verify environment
    verify_environment()
    
    # Step 2: Print configuration summary
    print_config_summary()
    
    # Step 3: Get Llama model path
    llama_model_path = get_llama_model_path()
    
    # Step 4: Initialize components
    sdxl, llama = initialize_components(llama_model_path=llama_model_path)
    
    # Step 5: Ask user what to run
    print("\nEXECUTION MODE")
    print("Choose what to run:")
    print(" 1. Full experiment (450 images, ~3-4 hours)")
    print(" 2. Specific configs (choose which ones)")
    print(" 3. TEST MODE (1 config, 1 story, ~3 min), RECOMMENDED FIRST")
    print(" 4. Dry run (validate stories only, no generation)")
    
    choice = input("\nEnter choice (1-4): ").strip()
    
    if choice == "1":
        # Full experiment
        print("\nStarting FULL experiment...")
        run_experiment(
            sdxl_generator=sdxl,
            llama_helper=llama,
            dry_run=False
        )
    
    elif choice == "2":
        # Specific configs
        print(f"\nAvailable configs:")
        for cfg in CONFIGURATIONS:
            print(f" {cfg.config_id}: {cfg.name}")
        
        config_ids_input = input("\nEnter config IDs (comma-separated, e.g., 1,2,3): ")
        
        try:
            config_ids = [int(x.strip()) for x in config_ids_input.split(',')]
            print(f"\nStarting configs: {config_ids}")
            
            run_experiment(
                configs_to_run=config_ids,
                sdxl_generator=sdxl,
                llama_helper=llama,
                dry_run=False
            )
        except ValueError:
            print("Invalid input! Please enter numbers separated by commas.")
            return
    
    elif choice == "3":
        # Test mode
        print("\nTEST MODE: Config 1 (Baseline), Story 01, 5 scenes")
        print(" Expected time: ~2-3 minutes")
        
        confirm = input("   Proceed? (y/n): ")
        if confirm.lower() == 'y':
            run_experiment(
                configs_to_run=[1],
                stories_to_process=[1],
                sdxl_generator=sdxl,
                llama_helper=llama,
                dry_run=False
            )
    
    elif choice == "4":
        # Dry run
        print("\nDRY RUN: Validating all stories (no image generation)")
        run_experiment(
            sdxl_generator=sdxl,
            llama_helper=llama,
            dry_run=True
        )
    
    else:
        print("Invalid choice!")
        return
    
    print("\nAll done!\n")


if __name__ == "__main__":
    main()
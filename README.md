[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/JonnyCerullo/sustainable-image-gen-ablation/blob/main/sustainable-image-gen-ablation.ipynb)

# Sequential Image Generation - Ablation Study

Systematic ablation study on sequential image generation pipelines using SDXL 1.0 and Llama 3 8B with complete environmental tracking.

## Project Overview

This study evaluates six pipeline configurations to isolate the contribution of individual components (style tokens, image-to-image conditioning, LLM prompt enhancement, story rewriting) while quantifying their environmental impact through CodeCarbon tracking.


## System Architecture

```
files/
├── config.py                    # Configuration and paths
├── sdxl_generator.py            # SDXL wrapper
├── llama_helper.py              # Llama 3 8B local inference
├── pipeline_orchestrator.py     # Main orchestrator with CodeCarbon tracking
├── main.py                      # Entry point and experiment runner
├── metrics_evaluation.py        # Quality metrics (LPIPS, CLIP, IQA, Anomaly)
└── ablation_analysis.py         # Component analysis and Pareto frontier
```

## Experimental Configurations

| ID | Name       | Style | I2I | LLM | Rewrite | Description                |
|----|------------|-------|-----|-----|---------|----------------------------|
| 1  | Baseline   | -     | -   | -   | -       | Minimal prompts, T2I only  |
| 2  | Only_Style | ✅   | -   | -    | -       | Manual style tokens        |
| 3  | Only_I2I   | -     | ✅ | -    | -       | Sequential conditioning    |
| 4  | Only_LLM   | -     | -   | ✅  | -       | Prompt enhancement         |
| 5  | Pipeline_B | ✅   | ✅  | ✅  | -       | Full pipeline minus rewrite |
| 6  | Pipeline_C | ✅   | ✅  | ✅  | ✅     | Complete pipeline           |

**Dataset:** 15 stories × 5 scenes × 6 configs = **450 images**


## Setup Instructions

### File Structure on Drive

Ensure this structure in `/content/drive/MyDrive/ColabNotebooks/sustainable-image-gen-ablation/`:
```
Industry/
├── files/                  # All .py files from repo
│   ├── stories_texts/     # Story .txt files (01.txt - 15.txt)
│   ├── config.py
│   ├── main.py
│   ├── llama_helper.py
│   └── ...
├── outputs/                # Generated images (auto-created)
├── emissions_logs/         # CodeCarbon logs (auto-created)
├── llama_model_path.txt   # Llama model cache path (auto-created)
└── AI_Industry_project.ipynb  # core project
```

### Hardware Requirements

- **Google Colab Free/Pro**
- **GPU**: T4 (15GB VRAM) or better 
- **RAM**: 12-15GB
- **Storage**: Google Drive with ~10GB for model cache + outputs
- **Runtime**: 12-14 hours for full experiment (450 images)

1. **Open Colab Notebook**
   - Upload `AI_Industry_project.ipynb` to Google Colab

2. **First-Time Setup**
   - Run **STEP 1** (Environment Setup and Dependencies)
   - **Runtime → Restart runtime**

3. **Execute Experiment**
   - **Run all cells sequentially** (Step 0 → Step 7)
   - When prompted (at step 7), choose execution mode:
     - Option 3: **Test mode** (5 images, ~3 min) ← **START HERE**
     - Option 2: Specific configs (custom selection)
     - Option 1: Full experiment (450 images, ~12-14 hours)


## Generated Outputs

```
outputs/
├── config_1_Baseline/
│   └── story_01/
│       ├── scene_01.png
│       ├── scene_02.png
│       ├── ...
│       └── metadata.json          # Prompts, timing, emissions
├── ablation_full_data.csv         # Complete metrics per config
├── ablation_contributions.csv     # Component deltas
├── ablation_pareto_frontier.png   # Quality vs CO₂ plot
└── ablation_component_contributions.png
```

```
emissions_log/
├── config1_story01_scene1/
│   └── emissions.csv
├── config1_story01_scene2/
│   └── emissions.csv
├── config1_story01_scene3/
│   └── emissions.csv
├── ...
│   └── ... 
```


## Key Technologies

- **SDXL 1.0**: Base image generation model
- **Llama 3 8B**: Local LLM for prompt enhancement (no API, fully tracked)
- **CodeCarbon**: Complete emissions tracking (CPU + GPU)
- **CLIP**: Text-image alignment scoring
- **LPIPS**: Perceptual similarity measurement
- **CLIP-IQA**: Image quality assessment


## Configuration Parameters

**SDXL Settings:**
- Inference steps: 25 (balance speed/quality)
- Guidance scale: 7.5
- Resolution: 1024×1024
- I2I strength: 0.6

**Llama 3 Settings:**
- Model: Meta-Llama-3-8B-Instruct-Q4_K_M (GGUF)
- Temperature: 0.7
- Max tokens: 60 (for enhance) and 200 (for rewrite)
- CPU threads: 8

## Notes

- **Minimal baseline prompts:** Study uses short prompts (e.g., "A princess plays with a golden ball") to isolate component contributions
- **Local LLM inference:** Llama 3 runs on CPU for complete emissions accounting (no external API)


## Author contact

Jonathan Cerullo Uyi - jonathan.cerullouyi@studio.unibo.it


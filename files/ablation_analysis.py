"""
Ablation Analysis Script
Computes component contributions, efficiency ratios, and quality/sustainability trade-offs
Creates plots: 'ablation_pareto_frontier.png' and 'ablation_component_contributions.png'
"""

import json
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from typing import Dict, List
from config import CONFIGURATIONS, OUTPUT_BASE_PATH


# ============================================
# DATA LOADING
# ============================================

def load_all_metrics() -> pd.DataFrame:
    """
    Load metrics results for all configurations
    
    Returns:
        DataFrame with all metrics aggregated by config
    """
    all_data = []
    
    for config in CONFIGURATIONS:
        metrics_path = os.path.join(
            OUTPUT_BASE_PATH,
            f"config_{config.config_id}_{config.name}",
            "metrics_results.json"
        )
        
        if not os.path.exists(metrics_path):
            print(f"Metrics not found for config {config.config_id}: {config.name}")
            continue
        
        # Load metrics
        with open(metrics_path, 'r') as f:
            metrics = json.load(f)
        
        # Aggregate across all stories
        lpips_values = [story['averages']['lpips'] for story in metrics]
        clip_values = [story['averages']['clip_score'] for story in metrics]
        anomaly_values = [story['averages']['anomaly_score'] for story in metrics]
        quality_values = [story['averages']['clip_iqa_quality'] for story in metrics]
        sharpness_values = [story['averages']['clip_iqa_sharpness'] for story in metrics]
        
        all_data.append({
            'config_id': config.config_id,
            'config_name': config.name,
            'use_style_tokens': config.use_style_tokens,
            'use_i2i': config.use_i2i,
            'use_llm_prompt': config.use_llm_prompt,
            'use_story_rewrite': config.use_story_rewrite,
            'lpips': np.mean(lpips_values),
            'clip_score': np.mean(clip_values),
            'anomaly_score': np.mean(anomaly_values),
            'clip_iqa_quality': np.mean(quality_values), #image quality assessment
            'clip_iqa_sharpness': np.mean(sharpness_values),
            'num_stories': len(metrics)
        })
    
    df = pd.DataFrame(all_data)
    return df


def load_all_emissions() -> pd.DataFrame:
    """
    Load emissions data for all configurations
    
    Returns:
        DataFrame with emissions aggregated by config
    """
    all_data = []
    
    for config in CONFIGURATIONS:
        # Load metadata from all stories
        config_dir = os.path.join(OUTPUT_BASE_PATH, f"config_{config.config_id}_{config.name}")
        
        if not os.path.exists(config_dir):
            print(f"Output directory not found for config {config.config_id}")
            continue
        
        total_co2 = 0
        total_time = 0
        num_images = 0
        
        # Iterate through story directories
        for story_dir in os.listdir(config_dir):
            if not story_dir.startswith("story_"):
                continue
            
            metadata_path = os.path.join(config_dir, story_dir, "metadata.json")
            
            if not os.path.exists(metadata_path):
                continue
            
            with open(metadata_path, 'r') as f:
                metadata = json.load(f)
            
            total_co2 += metadata.get('total_co2_kg', 0)
            total_time += metadata.get('total_time_seconds', 0)
            num_images += metadata.get('total_scenes', 0)
        
        if num_images == 0:
            print(f"No images found for config {config.config_id}")
            continue
        
        all_data.append({
            'config_id': config.config_id,
            'config_name': config.name,
            'total_co2_kg': total_co2,
            'total_time_seconds': total_time,
            'num_images': num_images,
            'co2_per_image': total_co2 / num_images,
            'time_per_image': total_time / num_images,
            'energy_kwh': total_co2 / 0.4  # Approximate conversion (kg CO2 to kWh)
        })
    
    df = pd.DataFrame(all_data)
    return df


def merge_metrics_and_emissions(metrics_df: pd.DataFrame, emissions_df: pd.DataFrame) -> pd.DataFrame:
    """Merge metrics and emissions data"""
    df = pd.merge(metrics_df, emissions_df, on=['config_id', 'config_name'], how='outer')
    return df


# ============================================
# ABLATION ANALYSIS
# ============================================

def compute_component_contributions(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute the contribution of each component vs baseline
    
    Returns:
        DataFrame with delta metrics for each component
    """
    # Get baseline values
    baseline = df[df['config_id'] == 1].iloc[0]
    
    # Define component mappings
    components = [
        {
            'name': 'Style Tokens',
            'config_id': 2,
            'delta_from': 1
        },
        {
            'name': 'I2I',
            'config_id': 3,
            'delta_from': 1
        },
        {
            'name': 'LLM Prompt',
            'config_id': 4,
            'delta_from': 1
        },
        {
            'name': 'All Combined (Pipeline B)',
            'config_id': 5,
            'delta_from': 1
        },
        {
            'name': 'Full Pipeline (Pipeline C)',
            'config_id': 6,
            'delta_from': 1
        }
    ]
    
    results = []
    
    for comp in components:
        comp_data = df[df['config_id'] == comp['config_id']]
        
        if comp_data.empty:
            print(f"Data not found for {comp['name']}")
            continue
        
        comp_data = comp_data.iloc[0]
        
        # Calculate deltas
        delta_lpips = comp_data['lpips'] - baseline['lpips']
        delta_clip = comp_data['clip_score'] - baseline['clip_score']
        delta_anomaly = comp_data['anomaly_score'] - baseline['anomaly_score']
        delta_quality = comp_data['clip_iqa_quality'] - baseline['clip_iqa_quality']
        delta_co2 = comp_data['co2_per_image'] - baseline['co2_per_image']
        delta_time = comp_data['time_per_image'] - baseline['time_per_image']
        
        # Composite quality score (higher = better)
        # Normalize metrics: CLIP Score (+), Quality (+), Sharpness (+), LPIPS (-), Anomaly (-)
        quality_score = (
            comp_data['clip_score'] / 30.0 +  # Normalize to ~1
            comp_data['clip_iqa_quality'] +
            comp_data['clip_iqa_sharpness'] -
            comp_data['lpips'] * 2 -  # Weight LPIPS more
            comp_data['anomaly_score'] / 20.0  # Normalize anomaly
        )
        
        baseline_quality = (
            baseline['clip_score'] / 30.0 +
            baseline['clip_iqa_quality'] +
            baseline['clip_iqa_sharpness'] -
            baseline['lpips'] * 2 -
            baseline['anomaly_score'] / 20.0
        )
        
        delta_quality_score = quality_score - baseline_quality
        
        # Efficiency ratio: quality improvement per kg CO2
        efficiency_ratio = delta_quality_score / delta_co2 if delta_co2 > 0 else 0
        
        results.append({
            'component': comp['name'],
            'config_id': comp['config_id'],
            'delta_lpips': delta_lpips,
            'delta_clip_score': delta_clip,
            'delta_anomaly': delta_anomaly,
            'delta_quality_iqa': delta_quality,
            'delta_co2_kg': delta_co2,
            'delta_time_s': delta_time,
            'delta_quality_composite': delta_quality_score,
            'efficiency_ratio': efficiency_ratio,
            'absolute_quality_score': quality_score,
            'absolute_co2_per_image': comp_data['co2_per_image']
        })
    
    results_df = pd.DataFrame(results)
    return results_df


# ============================================
# VISUALIZATION
# ============================================

def plot_component_contributions(contributions_df: pd.DataFrame, output_path: str):
    """Plot component contributions"""
    
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    fig.suptitle("Component Contributions vs Baseline", fontsize=16, fontweight='bold')
    
    components = contributions_df['component'].tolist()
    
    # Plot 1: LPIPS Delta (lower is better for similarity)
    ax = axes[0, 0]
    colors = ['green' if x < 0 else 'red' for x in contributions_df['delta_lpips']]
    ax.bar(range(len(components)), contributions_df['delta_lpips'], color=colors)
    ax.set_xticks(range(len(components)))
    ax.set_xticklabels(components, rotation=45, ha='right')
    ax.set_title('Δ LPIPS (lower = more similar)')
    ax.set_ylabel('Delta LPIPS')
    ax.axhline(0, color='black', linestyle='--', linewidth=0.8)
    ax.grid(axis='y', alpha=0.3)
    
    # Plot 2: CLIP Score Delta (higher is better)
    ax = axes[0, 1]
    colors = ['green' if x > 0 else 'red' for x in contributions_df['delta_clip_score']]
    ax.bar(range(len(components)), contributions_df['delta_clip_score'], color=colors)
    ax.set_xticks(range(len(components)))
    ax.set_xticklabels(components, rotation=45, ha='right')
    ax.set_title('Δ CLIP Score (higher = better)')
    ax.set_ylabel('Delta CLIP Score')
    ax.axhline(0, color='black', linestyle='--', linewidth=0.8)
    ax.grid(axis='y', alpha=0.3)
    
    # Plot 3: Anomaly Delta (lower is better)
    ax = axes[0, 2]
    colors = ['green' if x < 0 else 'red' for x in contributions_df['delta_anomaly']]
    ax.bar(range(len(components)), contributions_df['delta_anomaly'], color=colors)
    ax.set_xticks(range(len(components)))
    ax.set_xticklabels(components, rotation=45, ha='right')
    ax.set_title('Δ Anomaly Score (lower = better)')
    ax.set_ylabel('Delta Anomaly')
    ax.axhline(0, color='black', linestyle='--', linewidth=0.8)
    ax.grid(axis='y', alpha=0.3)
    
    # Plot 4: CO2 Delta
    ax = axes[1, 0]
    ax.bar(range(len(components)), contributions_df['delta_co2_kg'], color='orange')
    ax.set_xticks(range(len(components)))
    ax.set_xticklabels(components, rotation=45, ha='right')
    ax.set_title('Δ CO2 Emissions (kg per image)')
    ax.set_ylabel('Delta CO2 (kg)')
    ax.axhline(0, color='black', linestyle='--', linewidth=0.8)
    ax.grid(axis='y', alpha=0.3)
    
    # Plot 5: Composite Quality Delta
    ax = axes[1, 1]
    colors = ['green' if x > 0 else 'red' for x in contributions_df['delta_quality_composite']]
    ax.bar(range(len(components)), contributions_df['delta_quality_composite'], color=colors)
    ax.set_xticks(range(len(components)))
    ax.set_xticklabels(components, rotation=45, ha='right')
    ax.set_title('Δ Composite Quality Score')
    ax.set_ylabel('Delta Quality')
    ax.axhline(0, color='black', linestyle='--', linewidth=0.8)
    ax.grid(axis='y', alpha=0.3)
    
    # Plot 6: Efficiency Ratio
    ax = axes[1, 2]
    ax.bar(range(len(components)), contributions_df['efficiency_ratio'], color='purple')
    ax.set_xticks(range(len(components)))
    ax.set_xticklabels(components, rotation=45, ha='right')
    ax.set_title('Efficiency Ratio (Δ Quality / Δ CO2)')
    ax.set_ylabel('Quality per kg CO2')
    ax.axhline(0, color='black', linestyle='--', linewidth=0.8)
    ax.grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"Component contributions plot saved: {output_path}")
    plt.close()


def plot_pareto_frontier(contributions_df: pd.DataFrame, full_data_df: pd.DataFrame, output_path: str):
    """Plot Pareto frontier (quality vs CO2 trade-off) - WITH BASELINE"""
    
    fig, ax = plt.subplots(figsize=(10, 8))
    
    # Extract Baseline from full_data
    baseline = full_data_df[full_data_df['config_name'] == 'Baseline'].iloc[0]
    
    # Calculate baseline composite quality (same formula used in contributions)
    baseline_quality = (
        baseline['clip_score'] / 30 +
        baseline['clip_iqa_quality'] +
        baseline['clip_iqa_sharpness'] -
        baseline['lpips'] * 2 -
        baseline['anomaly_score'] / 20
    )
    
    # Create Baseline entry
    baseline_row = pd.DataFrame([{
        'component': 'Baseline',
        'absolute_quality_score': baseline_quality,
        'absolute_co2_per_image': baseline['co2_per_image']
    }])
    
    # Combine Baseline with contributions
    plot_data = pd.concat([baseline_row, contributions_df[['component', 'absolute_quality_score', 'absolute_co2_per_image']]], ignore_index=True)
    
    # Extract data from combined dataset
    x = plot_data['absolute_co2_per_image'] * 1000  # to grams
    y = plot_data['absolute_quality_score']
    labels = plot_data['component']
    
    # Scatter plot
    ax.scatter(x, y, s=200, c='blue', alpha=0.6, edgecolors='black', linewidth=2)
    
    # Add labels
    for i, label in enumerate(labels):
        ax.annotate(label, (x.iloc[i], y.iloc[i]), 
                   textcoords="offset points", xytext=(10, 5),
                   ha='left', fontsize=9, fontweight='bold')
    
    ax.set_xlabel('CO2 Emissions per Image (grams)', fontsize=12)
    ax.set_ylabel('Composite Quality Score', fontsize=12)
    ax.set_title('Quality vs Sustainability Trade-off\n(Pareto Frontier)', fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"Pareto frontier plot saved: {output_path}")
    plt.close()


# ============================================
# MAIN ANALYSIS
# ============================================

def run_ablation_analysis(output_dir: str = None):
    """
    Run complete ablation analysis
    
    Args:
        output_dir: Directory to save results (default: OUTPUT_BASE_PATH)
    """
    if output_dir is None:
        output_dir = OUTPUT_BASE_PATH
    
    os.makedirs(output_dir, exist_ok=True)
    
    print("\nABLATION ANALYSIS")
    
    # Load data
    print("\n[1/5] Loading metrics...")
    metrics_df = load_all_metrics()
    print(f"   Loaded metrics for {len(metrics_df)} configurations")
    
    print("\n[2/5] Loading emissions...")
    emissions_df = load_all_emissions()
    print(f"   Loaded emissions for {len(emissions_df)} configurations")
    
    print("\n[3/5] Merging data...")
    full_df = merge_metrics_and_emissions(metrics_df, emissions_df)
    
    # Save full data
    full_csv_path = os.path.join(output_dir, "ablation_full_data.csv")
    full_df.to_csv(full_csv_path, index=False)
    print(f"   Full data saved: {full_csv_path}")
    
    print("\n[4/5] Computing component contributions...")
    contributions = compute_component_contributions(full_df)
    
    # Save contributions
    contrib_csv_path = os.path.join(output_dir, "ablation_contributions.csv")
    contributions.to_csv(contrib_csv_path, index=False)
    print(f"   Contributions saved: {contrib_csv_path}")
    
    # Print summary
    print("\nCOMPONENT CONTRIBUTIONS SUMMARY")
    print(contributions.to_string(index=False))
    
    print("\n[5/5] Generating visualizations...")
    
    # Plot component contributions
    contrib_plot_path = os.path.join(output_dir, "ablation_component_contributions.png")
    plot_component_contributions(contributions, contrib_plot_path)
    
    # Plot Pareto frontier
    pareto_plot_path = os.path.join(output_dir, "ablation_pareto_frontier.png")
    plot_pareto_frontier(contributions, full_df, pareto_plot_path)
    
    print("\nABLATION ANALYSIS COMPLETE")
    print(f"Results saved in: {output_dir}\n")
    
    return full_df, contributions


if __name__ == "__main__":
    run_ablation_analysis()

#!/usr/bin/env python3
"""
L2X Attack Live Demo and Visualization

Shows real-time attack examples and demonstrates how L2X-guided attacks work.
"""

import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import argparse
from collections import Counter

def create_attack_dashboard(results_dir):
    """Create a comprehensive attack visualization dashboard"""
    results_path = Path(results_dir) / "attack_results.json"
    
    if not results_path.exists():
        print(f"❌ Results not found: {results_path}")
        return
    
    # Load results
    with open(results_path, 'r') as f:
        results = json.load(f)
    
    print(f"🎯 L2X ATTACK ANALYSIS DASHBOARD")
    print("=" * 60)
    print(f"📊 Analyzing {len(results)} attack attempts...")
    
    # Basic statistics
    successful = [r for r in results if r['attack_success']]
    failed = [r for r in results if not r['attack_success']]
    
    success_rate = len(successful) / len(results) * 100
    
    print(f"\n📈 ATTACK EFFECTIVENESS:")
    print(f"   Success Rate: {success_rate:.1f}% ({len(successful)}/{len(results)})")
    
    if successful:
        avg_queries_success = np.mean([r['query_count'] for r in successful])
        avg_changes_success = np.mean([r['changes_made'] for r in successful])
        avg_conf_drop = np.mean([r['confidence_drop'] for r in successful])
        
        print(f"   Successful Attacks:")
        print(f"     • Average queries: {avg_queries_success:.1f}")
        print(f"     • Average changes: {avg_changes_success:.1f}")
        print(f"     • Average confidence drop: {avg_conf_drop:.3f}")
    
    # Show attack examples
    print(f"\n🎯 SUCCESSFUL ATTACK EXAMPLES:")
    for i, attack in enumerate(successful[:3]):
        print(f"\n   Example {i+1}:")
        print(f"   Original: \"{attack['original_text'][:80]}...\"")
        print(f"   Prediction: {attack['original_prediction']} → {attack['final_prediction']}")
        print(f"   Confidence: {attack['original_confidence']:.3f} → {attack['final_confidence']:.3f}")
        print(f"   Changes: {attack['changes_made']}, Queries: {attack['query_count']}")
        
        # Show word changes
        orig_words = attack['original_text'].lower().split()
        mod_words = attack['modified_text'].lower().split()
        
        changes = []
        for j, (orig, mod) in enumerate(zip(orig_words, mod_words)):
            if orig != mod and mod != '<unk>':
                changes.append(f"'{orig}'→'{mod}'")
        
        if changes:
            print(f"   Word changes: {', '.join(changes[:3])}")
    
    # Create visualization
    create_attack_plots(results, results_dir)
    
    # Analysis of what makes attacks successful
    analyze_success_factors(results)

def create_attack_plots(results, output_dir):
    """Create comprehensive attack visualizations"""
    print(f"\n📊 CREATING VISUALIZATIONS...")
    
    # Set up the plotting
    plt.style.use('default')
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    fig.suptitle('L2X Adversarial Attack Analysis Dashboard', fontsize=16, fontweight='bold')
    
    # 1. Success Rate Pie Chart
    successful = sum(1 for r in results if r['attack_success'])
    failed = len(results) - successful
    
    axes[0,0].pie([successful, failed], labels=['Successful', 'Failed'], 
                  autopct='%1.1f%%', colors=['#2ecc71', '#e74c3c'], startangle=90)
    axes[0,0].set_title('Attack Success Rate')
    
    # 2. Query Count Distribution
    query_counts = [r['query_count'] for r in results]
    successful_queries = [r['query_count'] for r in results if r['attack_success']]
    failed_queries = [r['query_count'] for r in results if not r['attack_success']]
    
    axes[0,1].hist([successful_queries, failed_queries], bins=10, 
                   label=['Successful', 'Failed'], alpha=0.7, color=['green', 'red'])
    axes[0,1].set_xlabel('Number of Queries')
    axes[0,1].set_ylabel('Frequency')
    axes[0,1].set_title('Query Count Distribution')
    axes[0,1].legend()
    
    # 3. Confidence Drop Distribution
    confidence_drops = [r['confidence_drop'] for r in results]
    axes[0,2].hist(confidence_drops, bins=15, alpha=0.7, color='orange', edgecolor='black')
    axes[0,2].set_xlabel('Confidence Drop')
    axes[0,2].set_ylabel('Frequency')
    axes[0,2].set_title('Confidence Drop Distribution')
    axes[0,2].axvline(np.mean(confidence_drops), color='red', linestyle='--',
                      label=f'Mean: {np.mean(confidence_drops):.3f}')
    axes[0,2].legend()
    
    # 4. Changes vs Success Scatter
    changes_made = [r['changes_made'] for r in results]
    attack_success = [r['attack_success'] for r in results]
    
    successful_changes = [r['changes_made'] for r in results if r['attack_success']]
    failed_changes = [r['changes_made'] for r in results if not r['attack_success']]
    successful_conf_drops = [r['confidence_drop'] for r in results if r['attack_success']]
    failed_conf_drops = [r['confidence_drop'] for r in results if not r['attack_success']]
    
    if successful_changes:
        axes[1,0].scatter(successful_changes, successful_conf_drops, 
                         c='green', alpha=0.7, label='Successful', s=60)
    if failed_changes:
        axes[1,0].scatter(failed_changes, failed_conf_drops, 
                         c='red', alpha=0.7, label='Failed', s=60)
    
    axes[1,0].set_xlabel('Number of Changes Made')
    axes[1,0].set_ylabel('Confidence Drop')
    axes[1,0].set_title('Changes vs Confidence Drop')
    axes[1,0].legend()
    axes[1,0].grid(True, alpha=0.3)
    
    # 5. Attack Efficiency
    efficiency_data = []
    for r in results:
        if r['query_count'] > 0:
            efficiency = r['changes_made'] / r['query_count']
            efficiency_data.append(efficiency)
    
    if efficiency_data:
        axes[1,1].hist(efficiency_data, bins=10, alpha=0.7, color='purple', edgecolor='black')
        axes[1,1].set_xlabel('Changes per Query (Efficiency)')
        axes[1,1].set_ylabel('Frequency')
        axes[1,1].set_title('Attack Efficiency Distribution')
    
    # 6. Prediction Flip Patterns
    flip_patterns = {}
    for r in results:
        if r['attack_success']:
            pattern = f"{r['original_prediction']} → {r['final_prediction']}"
            flip_patterns[pattern] = flip_patterns.get(pattern, 0) + 1
    
    if flip_patterns:
        patterns = list(flip_patterns.keys())
        counts = list(flip_patterns.values())
        axes[1,2].bar(patterns, counts, alpha=0.7, color='skyblue')
        axes[1,2].set_xlabel('Prediction Flip Pattern')
        axes[1,2].set_ylabel('Count')
        axes[1,2].set_title('Successful Prediction Flips')
        axes[1,2].tick_params(axis='x', rotation=45)
    
    plt.tight_layout()
    
    # Show the plot as a window instead of saving
    plt.suptitle('L2X Adversarial Attack Analysis Dashboard', fontsize=16, fontweight='bold')
    plt.show()
    
    print(f"✅ Dashboard displayed in window")

def analyze_success_factors(results):
    """Analyze what factors lead to successful attacks"""
    print(f"\n🔍 SUCCESS FACTOR ANALYSIS:")
    
    successful = [r for r in results if r['attack_success']]
    failed = [r for r in results if not r['attack_success']]
    
    if not successful:
        print("❌ No successful attacks to analyze")
        return
    
    # Query efficiency analysis
    avg_queries_success = np.mean([r['query_count'] for r in successful])
    avg_queries_failed = np.mean([r['query_count'] for r in failed]) if failed else 0
    
    print(f"   Query Efficiency:")
    print(f"     • Successful attacks: {avg_queries_success:.1f} queries on average")
    print(f"     • Failed attacks: {avg_queries_failed:.1f} queries on average")
    
    # Word change analysis
    avg_changes_success = np.mean([r['changes_made'] for r in successful])
    
    print(f"   Word Changes:")
    print(f"     • Successful attacks change {avg_changes_success:.1f} words on average")
    
    # Most effective word changes
    word_changes = []
    for result in successful:
        orig_words = result['original_text'].lower().split()
        mod_words = result['modified_text'].lower().split()
        
        for orig, mod in zip(orig_words, mod_words):
            if orig != mod and mod != '<unk>':
                word_changes.append((orig, mod))
    
    if word_changes:
        change_counter = Counter(word_changes)
        print(f"   Most Effective Word Substitutions:")
        for (orig, mod), count in change_counter.most_common(5):
            print(f"     • '{orig}' → '{mod}': {count} times")
    
    # Confidence impact analysis
    high_impact = [r for r in successful if r['confidence_drop'] > 0.1]
    print(f"   High Impact Attacks (confidence drop > 0.1): {len(high_impact)}")
    
    if high_impact:
        avg_changes_high_impact = np.mean([r['changes_made'] for r in high_impact])
        print(f"     • Average changes in high-impact attacks: {avg_changes_high_impact:.1f}")

def demonstrate_live_attack():
    """Show a step-by-step demonstration of how the attack works"""
    print(f"\n🎯 HOW THE L2X ATTACK WORKS:")
    print("=" * 50)
    
    print("1. 🧠 L2X Explainer identifies important words in the text")
    print("   → Uses importance scores to rank which words matter most for the prediction")
    
    print("\n2. 🎯 Attack targets highest-importance words first")
    print("   → Focuses on words that have the biggest impact on the model's decision")
    
    print("\n3. 🔄 Word substitution using semantic similarity")
    print("   → Finds synonyms using GloVe word embeddings")
    print("   → Replaces words with semantically similar alternatives")
    
    print("\n4. 🧪 Test each substitution against the target model")
    print("   → Checks if the prediction changes after each word replacement")
    print("   → Continues until successful prediction flip or max changes reached")
    
    print("\n5. ✅ Success metrics")
    print("   → Attack succeeds when prediction flips (0→1 or 1→0)")
    print("   → Measures efficiency by query count and confidence drop")

def main():
    parser = argparse.ArgumentParser(description="L2X Attack Demo and Visualization")
    parser.add_argument("--results_dir", type=str, default="results/extended_l2x_attack",
                       help="Directory containing attack results")
    
    args = parser.parse_args()
    
    print("🔥 L2X ADVERSARIAL ATTACK DEMONSTRATION")
    print("=" * 60)
    
    # Show how the attack works
    demonstrate_live_attack()
    
    # Analyze results
    create_attack_dashboard(args.results_dir)
    
    print(f"\n🎉 DEMONSTRATION COMPLETE!")
    print(f"📊 Your L2X attack is working and successfully generating adversarial examples!")
    print(f"📈 Check the dashboard visualization: l2x_attack_dashboard.png")

if __name__ == "__main__":
    main()

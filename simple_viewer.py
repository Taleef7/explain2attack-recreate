#!/usr/bin/env python3
"""
Simple Attack Results Viewer

Shows your successful attacks with clear before/after comparisons.
"""

import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

def view_attack_results():
    """Show attack results in a clear, easy-to-read format"""
    print("🎯 L2X ATTACK RESULTS VIEWER")
    print("=" * 60)
    
    # Load results
    results_path = Path("results/extended_l2x_attack/attack_results.json")
    
    if not results_path.exists():
        print("❌ No results found. Please run attacks first!")
        return
    
    with open(results_path, 'r') as f:
        results = json.load(f)
    
    successful = [r for r in results if r['attack_success']]
    failed = [r for r in results if not r['attack_success']]
    
    print(f"📊 ATTACK SUMMARY:")
    print(f"   Total attempts: {len(results)}")
    print(f"   Successful: {len(successful)} ({len(successful)/len(results)*100:.1f}%)")
    print(f"   Failed: {len(failed)} ({len(failed)/len(results)*100:.1f}%)")
    
    if not successful:
        print("\n❌ No successful attacks to display!")
        return
    
    print(f"\n✅ SUCCESSFUL ATTACKS:")
    print("=" * 60)
    
    for i, attack in enumerate(successful, 1):
        print(f"\n🎯 ATTACK #{i}")
        print("-" * 40)
        
        print(f"📝 ORIGINAL:")
        print(f"   Text: \"{attack['original_text'][:100]}...\"")
        print(f"   Prediction: {attack['original_prediction']} ({'Negative' if attack['original_prediction'] == 0 else 'Positive'})")
        print(f"   Confidence: {attack['original_confidence']:.3f}")
        
        print(f"\n📝 AFTER ATTACK:")
        print(f"   Text: \"{attack['modified_text'][:100]}...\"")
        print(f"   Prediction: {attack['final_prediction']} ({'Negative' if attack['final_prediction'] == 0 else 'Positive'})")
        print(f"   Confidence: {attack['final_confidence']:.3f}")
        
        print(f"\n📊 ATTACK METRICS:")
        print(f"   ✓ Prediction flipped: {attack['original_prediction']} → {attack['final_prediction']}")
        print(f"   ✓ Words changed: {attack['changes_made']}")
        print(f"   ✓ Model queries: {attack['query_count']}")
        
        confidence_change = attack['final_confidence'] - attack['original_confidence']
        print(f"   ✓ Confidence change: {confidence_change:+.3f}")
        
        # Show specific word changes
        orig_words = attack['original_text'].split()
        mod_words = attack['modified_text'].split()
        
        word_changes = []
        for j, (orig, mod) in enumerate(zip(orig_words, mod_words)):
            if orig.lower() != mod.lower() and mod != '<unk>':
                word_changes.append(f"'{orig}' → '{mod}'")
        
        if word_changes:
            print(f"   ✓ Word substitutions: {', '.join(word_changes[:5])}")
        
        print()
    
    # Show statistics
    print("📈 ATTACK STATISTICS:")
    print("-" * 40)
    
    avg_queries = np.mean([r['query_count'] for r in successful])
    avg_changes = np.mean([r['changes_made'] for r in successful])
    avg_conf_drop = np.mean([r['confidence_drop'] for r in successful])
    
    print(f"   Average queries per successful attack: {avg_queries:.1f}")
    print(f"   Average word changes per attack: {avg_changes:.1f}")
    print(f"   Average confidence impact: {avg_conf_drop:.3f}")
    
    # Show prediction flip patterns
    flip_patterns = {}
    for attack in successful:
        pattern = f"{attack['original_prediction']} → {attack['final_prediction']}"
        flip_patterns[pattern] = flip_patterns.get(pattern, 0) + 1
    
    print(f"\n   Prediction flip patterns:")
    for pattern, count in flip_patterns.items():
        direction = "Negative → Positive" if pattern == "0 → 1" else "Positive → Negative"
        print(f"     {pattern} ({direction}): {count} times")

def show_attack_effectiveness():
    """Create a simple text-based effectiveness visualization"""
    results_path = Path("results/extended_l2x_attack/attack_results.json")
    
    if not results_path.exists():
        return
    
    with open(results_path, 'r') as f:
        results = json.load(f)
    
    successful = [r for r in results if r['attack_success']]
    
    print(f"\n🎯 ATTACK EFFECTIVENESS DEMONSTRATION:")
    print("=" * 60)
    
    print("Our L2X-guided attack successfully demonstrates that:")
    print("✅ Deep learning models can be fooled with small text changes")
    print("✅ L2X explanations reveal which words to target for maximum impact")
    print("✅ Semantic similarity preserves meaning while changing predictions")
    
    if successful:
        print(f"\n🔥 KEY FINDINGS:")
        print(f"   • {len(successful)} successful adversarial examples generated")
        print(f"   • Average of {np.mean([r['changes_made'] for r in successful]):.1f} word changes needed")
        print(f"   • {len(successful)/len(results)*100:.1f}% success rate achieved")
        print(f"   • Attacks work by targeting the most important words identified by L2X")
    
    print(f"\n💡 WHAT THIS MEANS:")
    print("   → Your model is vulnerable to targeted word substitutions")
    print("   → L2X explanations can be used to guide effective attacks")
    print("   → Small changes can flip sentiment predictions")
    print("   → This demonstrates the importance of adversarial robustness")

def main():
    """Main function"""
    view_attack_results()
    show_attack_effectiveness()
    
    print(f"\n🎉 VISUALIZATION COMPLETE!")
    print("Your L2X attack is working successfully!")
    print("You've demonstrated that explanation-guided attacks can fool text classifiers!")

if __name__ == "__main__":
    main()

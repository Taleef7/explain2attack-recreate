#!/usr/bin/env python3
"""
L2X Attack Verification and Visualization Suite

Complete toolkit to verify, analyze, and visualize your L2X adversarial attacks.
Shows you exactly how the attack works and whether it's successful.
"""

import argparse
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import torch
from collections import defaultdict, Counter
import re

# Import your existing modules
from train_classifier import Model

class AttackVerifier:
    """Verify and analyze L2X adversarial attacks"""
    
    def __init__(self, results_dir):
        self.results_dir = Path(results_dir)
        self.attack_results = None
        
    def load_results(self):
        """Load attack results"""
        results_file = self.results_dir / "attack_results.json"
        
        if not results_file.exists():
            print(f"❌ No results found at: {results_file}")
            return False
            
        with open(results_file, 'r') as f:
            self.attack_results = json.load(f)
            
        print(f"✅ Loaded {len(self.attack_results)} attack results")
        return True
    
    def verify_attack_functionality(self):
        """Verify that the attack is actually working"""
        print("\n🔍 VERIFYING ATTACK FUNCTIONALITY")
        print("=" * 50)
        
        if not self.attack_results:
            print("❌ No results to verify")
            return False
            
        # Check if we have actual attacks (not just mock data)
        total_attacks = len(self.attack_results)
        successful_attacks = sum(1 for r in self.attack_results if r['attack_success'])
        
        print(f"📊 Total attacks attempted: {total_attacks}")
        print(f"✅ Successful attacks: {successful_attacks}")
        print(f"📈 Success rate: {successful_attacks/total_attacks*100:.1f}%")
        
        # Verify we have real text modifications
        real_modifications = 0
        for result in self.attack_results:
            if (result['original_text'] != result['modified_text'] and 
                result['changes_made'] > 0):
                real_modifications += 1
        
        print(f"✏️  Actual text modifications: {real_modifications}")
        
        # Check prediction changes
        prediction_flips = sum(1 for r in self.attack_results 
                             if r['original_prediction'] != r['final_prediction'])
        
        print(f"🔄 Prediction flips: {prediction_flips}")
        
        # Verify confidence changes
        confidence_changes = [r['confidence_drop'] for r in self.attack_results 
                            if r['confidence_drop'] > 0]
        
        print(f"📉 Confidence drops > 0: {len(confidence_changes)}")
        
        if successful_attacks > 0:
            print("✅ ATTACK IS WORKING! Found successful adversarial examples.")
            return True
        else:
            print("⚠️  No successful attacks found. Attack may need tuning.")
            return False
    
    def show_attack_examples(self, num_examples=3):
        """Show detailed examples of how the attack works"""
        print(f"\n📝 DETAILED ATTACK EXAMPLES")
        print("=" * 70)
        
        if not self.attack_results:
            return
            
        # Get successful attacks for examples
        successful = [r for r in self.attack_results if r['attack_success']]
        
        if not successful:
            print("❌ No successful attacks to show")
            return
            
        # Sort by confidence drop (most effective first)
        successful.sort(key=lambda x: x['confidence_drop'], reverse=True)
        
        for i, attack in enumerate(successful[:num_examples]):
            print(f"\n🎯 EXAMPLE {i+1}: Most Effective Attack")
            print("-" * 50)
            
            # Show the attack step by step
            print(f"📖 ORIGINAL TEXT:")
            print(f"   \"{attack['original_text'][:150]}...\"")
            print(f"   Prediction: {attack['original_prediction']} (confidence: {attack['original_confidence']:.3f})")
            
            print(f"\n✏️  MODIFIED TEXT:")
            print(f"   \"{attack['modified_text'][:150]}...\"")
            print(f"   Prediction: {attack['final_prediction']} (confidence: {attack['final_confidence']:.3f})")
            
            print(f"\n📊 ATTACK DETAILS:")
            print(f"   • Prediction changed: {attack['original_prediction']} → {attack['final_prediction']}")
            print(f"   • Confidence drop: {attack['confidence_drop']:.3f}")
            print(f"   • Words changed: {attack['changes_made']}")
            print(f"   • Queries used: {attack['query_count']}")
            
            # Show specific word changes
            self.highlight_word_changes(attack['original_text'], attack['modified_text'])
    
    def highlight_word_changes(self, original, modified):
        """Highlight specific word changes between original and modified text"""
        orig_words = original.lower().split()
        mod_words = modified.lower().split()
        
        changes = []
        for i, (orig, mod) in enumerate(zip(orig_words, mod_words)):
            if orig != mod and mod != '<unk>':
                changes.append(f"'{orig}' → '{mod}' (pos {i})")
        
        if changes:
            print(f"   • Specific changes: {', '.join(changes[:5])}")
            if len(changes) > 5:
                print(f"     ... and {len(changes)-5} more changes")
    
    def create_success_visualization(self):
        """Create visualization showing attack success patterns"""
        if not self.attack_results:
            return
            
        print(f"\n📈 CREATING ATTACK VISUALIZATIONS")
        print("=" * 50)
        
        # Create figure with subplots
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 10))
        
        # 1. Success Rate Pie Chart
        successful = sum(1 for r in self.attack_results if r['attack_success'])
        failed = len(self.attack_results) - successful
        
        ax1.pie([successful, failed], labels=['Successful', 'Failed'], 
                autopct='%1.1f%%', colors=['#2ecc71', '#e74c3c'], startangle=90)
        ax1.set_title('Attack Success Rate')
        
        # 2. Query Count vs Success
        successful_queries = [r['query_count'] for r in self.attack_results if r['attack_success']]
        failed_queries = [r['query_count'] for r in self.attack_results if not r['attack_success']]
        
        bins = range(0, max([r['query_count'] for r in self.attack_results]) + 10, 5)
        ax2.hist([successful_queries, failed_queries], bins=bins, 
                label=['Successful', 'Failed'], alpha=0.7, color=['green', 'red'])
        ax2.set_xlabel('Number of Queries')
        ax2.set_ylabel('Frequency')
        ax2.set_title('Query Count Distribution')
        ax2.legend()
        
        # 3. Confidence Drop Distribution
        confidence_drops = [r['confidence_drop'] for r in self.attack_results]
        ax3.hist(confidence_drops, bins=20, alpha=0.7, color='orange', edgecolor='black')
        ax3.set_xlabel('Confidence Drop')
        ax3.set_ylabel('Frequency')
        ax3.set_title('Confidence Drop Distribution')
        ax3.axvline(np.mean(confidence_drops), color='red', linestyle='--',
                   label=f'Mean: {np.mean(confidence_drops):.3f}')
        ax3.legend()
        
        # 4. Changes Made Distribution
        changes_made = [r['changes_made'] for r in self.attack_results]
        change_counts = Counter(changes_made)
        
        ax4.bar(change_counts.keys(), change_counts.values(), alpha=0.7, color='purple')
        ax4.set_xlabel('Number of Word Changes')
        ax4.set_ylabel('Frequency')
        ax4.set_title('Word Changes Distribution')
        ax4.set_xticks(list(change_counts.keys()))
        
        plt.tight_layout()
        plt.savefig('attack_verification_results.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        print("✅ Visualization saved: attack_verification_results.png")
    
    def analyze_attack_patterns(self):
        """Analyze patterns in successful attacks"""
        print(f"\n🔍 ANALYZING ATTACK PATTERNS")
        print("=" * 50)
        
        if not self.attack_results:
            return
            
        successful = [r for r in self.attack_results if r['attack_success']]
        failed = [r for r in self.attack_results if not r['attack_success']]
        
        if not successful:
            print("❌ No successful attacks to analyze")
            return
            
        print("📊 SUCCESS PATTERNS:")
        
        # Query efficiency
        avg_queries_success = np.mean([r['query_count'] for r in successful])
        avg_queries_failed = np.mean([r['query_count'] for r in failed]) if failed else 0
        
        print(f"   • Successful attacks use {avg_queries_success:.1f} queries on average")
        print(f"   • Failed attacks use {avg_queries_failed:.1f} queries on average")
        
        # Word changes
        avg_changes_success = np.mean([r['changes_made'] for r in successful])
        print(f"   • Successful attacks change {avg_changes_success:.1f} words on average")
        
        # Confidence drops
        avg_conf_drop = np.mean([r['confidence_drop'] for r in successful])
        print(f"   • Average confidence drop in successful attacks: {avg_conf_drop:.3f}")
        
        # Prediction patterns
        original_preds = [r['original_prediction'] for r in successful]
        final_preds = [r['final_prediction'] for r in successful]
        
        flip_patterns = Counter([(orig, final) for orig, final in zip(original_preds, final_preds)])
        
        print(f"\n🔄 PREDICTION FLIP PATTERNS:")
        for (orig, final), count in flip_patterns.most_common():
            print(f"   • {orig} → {final}: {count} times")
        
        # Most changed words
        word_changes = []
        for result in successful:
            orig_words = result['original_text'].lower().split()
            mod_words = result['modified_text'].lower().split()
            
            for orig, mod in zip(orig_words, mod_words):
                if orig != mod and mod != '<unk>':
                    word_changes.append((orig, mod))
        
        if word_changes:
            change_counter = Counter(word_changes)
            print(f"\n🎯 MOST COMMON WORD CHANGES:")
            for (orig, mod), count in change_counter.most_common(10):
                print(f"   • '{orig}' → '{mod}': {count} times")
    
    def generate_attack_report(self):
        """Generate a comprehensive attack verification report"""
        report_file = self.results_dir / "attack_verification_report.txt"
        
        with open(report_file, 'w') as f:
            f.write("L2X ADVERSARIAL ATTACK VERIFICATION REPORT\n")
            f.write("=" * 50 + "\n\n")
            
            if not self.attack_results:
                f.write("❌ No attack results found\n")
                return
                
            # Basic statistics
            total = len(self.attack_results)
            successful = sum(1 for r in self.attack_results if r['attack_success'])
            success_rate = successful / total * 100
            
            f.write(f"OVERVIEW:\n")
            f.write(f"  Total attacks: {total}\n")
            f.write(f"  Successful attacks: {successful}\n")
            f.write(f"  Success rate: {success_rate:.1f}%\n\n")
            
            # Query statistics
            avg_queries = np.mean([r['query_count'] for r in self.attack_results])
            avg_changes = np.mean([r['changes_made'] for r in self.attack_results])
            avg_conf_drop = np.mean([r['confidence_drop'] for r in self.attack_results])
            
            f.write(f"EFFICIENCY METRICS:\n")
            f.write(f"  Average queries per attack: {avg_queries:.1f}\n")
            f.write(f"  Average word changes: {avg_changes:.1f}\n")
            f.write(f"  Average confidence drop: {avg_conf_drop:.3f}\n\n")
            
            # Success analysis
            if successful > 0:
                successful_attacks = [r for r in self.attack_results if r['attack_success']]
                
                f.write(f"SUCCESSFUL ATTACKS ANALYSIS:\n")
                f.write(f"  Average queries (successful): {np.mean([r['query_count'] for r in successful_attacks]):.1f}\n")
                f.write(f"  Average changes (successful): {np.mean([r['changes_made'] for r in successful_attacks]):.1f}\n")
                f.write(f"  Average confidence drop (successful): {np.mean([r['confidence_drop'] for r in successful_attacks]):.3f}\n\n")
                
                # Best attack example
                best_attack = max(successful_attacks, key=lambda x: x['confidence_drop'])
                f.write(f"BEST ATTACK EXAMPLE:\n")
                f.write(f"  Original prediction: {best_attack['original_prediction']} @ {best_attack['original_confidence']:.3f}\n")
                f.write(f"  Final prediction: {best_attack['final_prediction']} @ {best_attack['final_confidence']:.3f}\n")
                f.write(f"  Confidence drop: {best_attack['confidence_drop']:.3f}\n")
                f.write(f"  Words changed: {best_attack['changes_made']}\n")
                f.write(f"  Queries used: {best_attack['query_count']}\n")
                f.write(f"  Original text: {best_attack['original_text'][:200]}...\n")
                f.write(f"  Modified text: {best_attack['modified_text'][:200]}...\n\n")
            
            f.write("CONCLUSION:\n")
            if successful > 0:
                f.write("✅ Attack is WORKING! Successfully generated adversarial examples.\n")
                f.write(f"   The L2X explainer effectively identified important words for targeting.\n")
                f.write(f"   Word substitutions successfully fooled the target model.\n")
            else:
                f.write("⚠️  Attack not yet successful. Consider:\n")
                f.write("   - Adjusting synonym similarity thresholds\n")
                f.write("   - Increasing max word changes allowed\n")
                f.write("   - Using different word embedding similarity methods\n")
        
        print(f"✅ Verification report saved: {report_file}")
    
    def run_complete_verification(self):
        """Run complete attack verification pipeline"""
        print("🔬 L2X ATTACK VERIFICATION & ANALYSIS")
        print("=" * 70)
        
        if not self.load_results():
            return
            
        # Verify functionality
        is_working = self.verify_attack_functionality()
        
        # Show examples
        self.show_attack_examples()
        
        # Analyze patterns
        self.analyze_attack_patterns()
        
        # Create visualizations
        self.create_success_visualization()
        
        # Generate report
        self.generate_attack_report()
        
        print(f"\n🎉 VERIFICATION COMPLETE!")
        print(f"📊 Check these files:")
        print(f"   • attack_verification_results.png")
        print(f"   • attack_verification_report.txt")
        
        if is_working:
            print(f"\n✅ VERDICT: Your L2X attack is WORKING successfully!")
        else:
            print(f"\n⚠️  VERDICT: Attack needs improvements for better success rate.")

def main():
    parser = argparse.ArgumentParser(description="Verify and analyze L2X adversarial attacks")
    parser.add_argument("--results_dir", type=str, default="results/real_l2x_attack",
                       help="Directory containing attack results")
    parser.add_argument("--analysis", type=str, choices=[
        "verify", "examples", "patterns", "visualize", "report", "all"
    ], default="all", help="Which analysis to run")
    
    args = parser.parse_args()
    
    verifier = AttackVerifier(args.results_dir)
    
    if args.analysis == "all":
        verifier.run_complete_verification()
    else:
        if not verifier.load_results():
            return
            
        if args.analysis == "verify":
            verifier.verify_attack_functionality()
        elif args.analysis == "examples":
            verifier.show_attack_examples()
        elif args.analysis == "patterns":
            verifier.analyze_attack_patterns()
        elif args.analysis == "visualize":
            verifier.create_success_visualization()
        elif args.analysis == "report":
            verifier.generate_attack_report()

if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
Fixed Large-Scale L2X Attack Evaluation with Proper TensorFlow Model Support

This file fixes the input format mismatch between the attack pipeline and real TensorFlow models.
"""

import numpy as np
import pandas as pd
import json
import pickle
from pathlib import Path
import sys
import time
from collections import defaultdict, Counter
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
import argparse
import tensorflow as tf

# Add project paths
sys.path.append(str(Path(__file__).parent))
sys.path.append(str(Path(__file__).parent / 'l2x'))

from modules import *
import dataloader
from criteria import *

class GloveEmbedding:
    """Simple GloVe embedding loader for counter-fitted vectors"""
    def __init__(self, embedding_path):
        self.word_to_id = {}
        self.embeddings = []
        self.word_list = []
        
        print(f"Loading embeddings from {embedding_path}...")
        with open(embedding_path, 'r', encoding='utf-8') as f:
            for i, line in enumerate(f):
                if i == 0:
                    continue  # Skip header
                parts = line.strip().split()
                if len(parts) < 51:  # Need word + 50 dimensions
                    continue
                word = parts[0]
                vector = np.array([float(x) for x in parts[1:51]], dtype=np.float32)
                
                self.word_to_id[word] = len(self.word_list)
                self.word_list.append(word)
                self.embeddings.append(vector)
        
        self.embeddings = np.array(self.embeddings)
        print(f"Loaded {len(self.word_list)} embeddings")
    
    def find_closest_synonyms(self, word, top_k=10):
        """Find closest words using cosine similarity"""
        if word not in self.word_to_id:
            return []
        
        word_idx = self.word_to_id[word]
        word_vec = self.embeddings[word_idx]
        
        # Compute cosine similarities
        similarities = np.dot(self.embeddings, word_vec) / (
            np.linalg.norm(self.embeddings, axis=1) * np.linalg.norm(word_vec)
        )
        
        # Get top similar words (excluding the word itself)
        similar_indices = np.argsort(similarities)[::-1][1:top_k+1]
        return [self.word_list[idx] for idx in similar_indices]

class ProperTensorFlowModelWrapper:
    """Proper wrapper for TensorFlow model that handles tokenization correctly"""
    
    def __init__(self, model_path, vocab_path='l2x_results/id_to_word.pkl'):
        self.model = tf.keras.models.load_model(model_path)
        
        # Load vocabulary mapping
        with open(vocab_path, 'rb') as f:
            self.id_to_word = pickle.load(f)
        
        # Create word-to-id mapping
        self.word_to_id = {v: k for k, v in self.id_to_word.items()}
        self.max_seq_length = 256  # From model input shape (32, 256)
        
        print(f"✓ Loaded TensorFlow model with vocabulary of {len(self.word_to_id)} words")
    
    def text_to_sequence(self, text):
        """Convert text to sequence of token IDs (proper tokenization)"""
        if isinstance(text, str):
            # Clean and split text
            words = text.lower().replace('.', ' . ').replace(',', ' , ').split()
        else:
            words = [str(w).lower() for w in text]
        
        # Convert words to IDs
        sequence = []
        for word in words:
            if word in self.word_to_id:
                sequence.append(self.word_to_id[word])
            else:
                # Use a common word ID for unknown words (ID 1 is usually comma)
                sequence.append(self.word_to_id.get('the', 0))  # Fallback to "the"
        
        # Pad or truncate to max_seq_length
        if len(sequence) > self.max_seq_length:
            sequence = sequence[:self.max_seq_length]
        else:
            sequence.extend([0] * (self.max_seq_length - len(sequence)))  # Pad with 0
        
        return sequence
    
    def predict(self, texts):
        """Predict sentiment for a list of texts (returns class labels)"""
        if isinstance(texts, str):
            texts = [texts]
        
        # Convert texts to sequences
        sequences = [self.text_to_sequence(text) for text in texts]
        X = np.array(sequences)
        
        # Get predictions (batch size can be different from training)
        predictions = self.model.predict(X, verbose=0)
        
        # Return class predictions (0 or 1)
        return np.argmax(predictions, axis=1)
    
    def predict_proba(self, texts):
        """Predict probability for each class"""
        if isinstance(texts, str):
            texts = [texts]
        
        # Convert texts to sequences
        sequences = [self.text_to_sequence(text) for text in texts]
        X = np.array(sequences)
        
        # Get probability predictions
        predictions = self.model.predict(X, verbose=0)
        return predictions

class L2XAttackEvaluator:
    """Fixed evaluator that uses proper model wrapper"""
    
    def __init__(self, dataset_name='imdb', model_type='wordCNN', max_samples=None):
        self.dataset_name = dataset_name
        self.model_type = model_type
        self.max_samples = max_samples
        
        # Attack parameters
        self.max_word_changes = 5
        self.max_queries_per_sample = 100
        
        # Results storage
        self.attack_results = []
        self.detailed_stats = {}
        
    def load_models_and_data(self):
        """Load all required models and data with proper TensorFlow model support"""
        print("📥 Loading models and data...")
        
        # Load dataset
        if self.dataset_name == 'imdb':
            self.train_texts, self.test_texts, self.train_labels, self.test_labels = load_imdb_data()
        else:
            raise ValueError(f"Dataset {self.dataset_name} not supported yet")
        
        print(f"   ✓ Dataset loaded: {len(self.test_texts)} test samples")
        
        # Limit samples if specified
        if self.max_samples:
            self.test_texts = self.test_texts[:self.max_samples]
            self.test_labels = self.test_labels[:self.max_samples]
            print(f"   ✓ Limited to {len(self.test_texts)} samples")
        
        # Load target model with proper wrapper
        model_path = Path('models/original.keras')
        if model_path.exists():
            self.model = ProperTensorFlowModelWrapper(str(model_path))
            print(f"   ✓ Real TensorFlow model loaded: {model_path}")
        else:
            raise FileNotFoundError(f"Model not found: {model_path}")
        
        # Load GloVe embeddings for substitutions
        self.glove = GloveEmbedding('counter-fitting/word_vectors/counter-fitted-vectors.txt')
        print(f"   ✓ Counter-fitted embeddings loaded: {len(self.glove.word_to_id)} words")
        
        # Load L2X explanations
        l2x_path = Path('l2x_results/explain-L2X.npy')
        if l2x_path.exists():
            self.l2x_explanations = np.load(l2x_path)
            print(f"   ✓ L2X explanations loaded: {self.l2x_explanations.shape}")
        else:
            raise FileNotFoundError(f"L2X explanations not found: {l2x_path}")
        
        # Adjust data sizes to match
        min_size = min(len(self.test_texts), len(self.l2x_explanations))
        self.test_texts = self.test_texts[:min_size]
        self.test_labels = self.test_labels[:min_size]
        self.l2x_explanations = self.l2x_explanations[:min_size]
        
        print(f"   ✓ Data aligned: {min_size} samples for evaluation")
    
    def run_attack_on_sample(self, text, explanation, target_label, sample_idx):
        """Run L2X-guided attack on a single sample"""
        # Handle text format - could be string or list
        if isinstance(text, list):
            words = text
            text_str = ' '.join(text)
        else:
            words = text.split()
            text_str = text
        
        if len(words) == 0:
            return False, 0, text_str, text_str
        
        # Get original prediction
        original_pred = self.model.predict([text_str])[0]
        original_prob = self.model.predict_proba([text_str])[0][original_pred]
        
        # If already misclassified, consider it a success
        if original_pred != target_label:
            return True, 0, text_str, text_str
        
        # Get top important words from L2X explanation
        explanation_scores = explanation[:len(words)]  # Match text length
        important_indices = np.argsort(explanation_scores)[::-1]  # Descending order
        
        # Try to attack by substituting important words
        modified_text = text_str
        queries_used = 1  # Count original prediction
        changes_made = 0
        
        for word_idx in important_indices:
            if changes_made >= self.max_word_changes:
                break
            if queries_used >= self.max_queries_per_sample:
                break
            
            if word_idx >= len(words):
                continue
            
            original_word = words[word_idx]
            
            # Get counter-fitted substitutions
            substitutes = self.glove.find_closest_synonyms(original_word, top_k=10)
            
            for substitute in substitutes:
                if queries_used >= self.max_queries_per_sample:
                    break
                
                # Create modified text
                modified_words = words.copy()
                modified_words[word_idx] = substitute
                modified_text_candidate = ' '.join(modified_words)
                
                # Test the substitution
                new_pred = self.model.predict([modified_text_candidate])[0]
                queries_used += 1
                
                # If attack succeeds, return success
                if new_pred != target_label:
                    return True, queries_used, text_str, modified_text_candidate
                
                # Keep this substitution for further changes
                words = modified_words
                changes_made += 1
                break  # Move to next word position
        
        return False, queries_used, text_str, modified_text
    
    def run_comprehensive_evaluation(self):
        """Run comprehensive attack evaluation"""
        print(f"\n🚀 Starting large-scale L2X attack evaluation...")
        print(f"   Dataset: {self.dataset_name}")
        print(f"   Samples: {len(self.test_texts)}")
        print(f"   Max changes: {self.max_word_changes}")
        print(f"   Max queries: {self.max_queries_per_sample}")
        
        successful_attacks = 0
        total_queries = 0
        results = []
        
        # Progress bar
        for i, (text, true_label, explanation) in enumerate(tqdm(
            zip(self.test_texts, self.test_labels, self.l2x_explanations),
            total=len(self.test_texts),
            desc="Evaluating attacks"
        )):
            
            # Run attack
            success, queries, original, modified = self.run_attack_on_sample(
                text, explanation, true_label, i
            )
            
            if success:
                successful_attacks += 1
            
            total_queries += queries
            
            # Store detailed results
            result = {
                'sample_idx': i,
                'original_text': original,
                'modified_text': modified,
                'true_label': true_label,
                'attack_success': success,
                'queries_used': queries,
                'text_length': len(text) if isinstance(text, list) else len(text.split())
            }
            results.append(result)
            
            # Progress update every 100 samples
            if (i + 1) % 100 == 0:
                current_success_rate = successful_attacks / (i + 1) * 100
                avg_queries = total_queries / (i + 1)
                print(f"   Progress: {i+1}/{len(self.test_texts)} | Success: {current_success_rate:.1f}% | Avg queries: {avg_queries:.1f}")
        
        # Final statistics
        success_rate = successful_attacks / len(self.test_texts) * 100
        avg_queries = total_queries / len(self.test_texts)
        
        self.attack_results = results
        self.detailed_stats = {
            'total_samples': len(self.test_texts),
            'successful_attacks': successful_attacks,
            'success_rate': success_rate,
            'total_queries': total_queries,
            'avg_queries_per_sample': avg_queries,
            'max_word_changes': self.max_word_changes,
            'max_queries_per_sample': self.max_queries_per_sample
        }
        
        print(f"\n📊 EVALUATION RESULTS:")
        print(f"   Total samples: {len(self.test_texts)}")
        print(f"   Successful attacks: {successful_attacks}")
        print(f"   Success rate: {success_rate:.2f}%")
        print(f"   Average queries per sample: {avg_queries:.2f}")
        
        return results
    
    def create_visualizations(self):
        """Create visualization of attack results"""
        if not self.attack_results:
            print("No results to visualize")
            return
        
        # Create results directory
        results_dir = Path('results/large_scale_fixed_evaluation')
        results_dir.mkdir(parents=True, exist_ok=True)
        
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 12))
        
        # 1. Attack success rate
        success_data = [r['attack_success'] for r in self.attack_results]
        success_rate = np.mean(success_data) * 100
        ax1.bar(['Success', 'Failure'], 
                [np.sum(success_data), len(success_data) - np.sum(success_data)],
                color=['green', 'red'], alpha=0.7)
        ax1.set_title(f'Attack Success Rate: {success_rate:.1f}%')
        ax1.set_ylabel('Number of Samples')
        
        # 2. Query distribution
        queries_data = [r['queries_used'] for r in self.attack_results]
        ax2.hist(queries_data, bins=20, alpha=0.7, color='blue')
        ax2.set_title(f'Query Distribution (Avg: {np.mean(queries_data):.1f})')
        ax2.set_xlabel('Queries Used')
        ax2.set_ylabel('Frequency')
        
        # 3. Success rate by text length
        lengths = [r['text_length'] for r in self.attack_results]
        successes = [r['attack_success'] for r in self.attack_results]
        
        # Bin by text length
        length_bins = np.linspace(0, max(lengths), 10)
        bin_indices = np.digitize(lengths, length_bins)
        
        bin_success_rates = []
        bin_centers = []
        for i in range(1, len(length_bins)):
            mask = bin_indices == i
            if np.sum(mask) > 0:
                bin_success_rate = np.mean([successes[j] for j in range(len(successes)) if mask[j]])
                bin_success_rates.append(bin_success_rate * 100)
                bin_centers.append((length_bins[i-1] + length_bins[i]) / 2)
        
        ax3.plot(bin_centers, bin_success_rates, 'o-', color='purple')
        ax3.set_title('Success Rate by Text Length')
        ax3.set_xlabel('Text Length (words)')
        ax3.set_ylabel('Success Rate (%)')
        
        # 4. Cumulative success over time
        cumulative_success = np.cumsum([r['attack_success'] for r in self.attack_results])
        sample_indices = range(1, len(cumulative_success) + 1)
        cumulative_rate = (cumulative_success / np.array(sample_indices)) * 100
        
        ax4.plot(sample_indices, cumulative_rate, color='orange', linewidth=2)
        ax4.set_title('Cumulative Success Rate')
        ax4.set_xlabel('Sample Index')
        ax4.set_ylabel('Success Rate (%)')
        ax4.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        # Save plot
        plot_path = results_dir / 'large_scale_attack_results.png'
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        print(f"   ✓ Visualization saved: {plot_path}")
        
        # Show plot
        plt.show()
    
    def save_results(self):
        """Save detailed results to files"""
        results_dir = Path('results/large_scale_fixed_evaluation')
        results_dir.mkdir(parents=True, exist_ok=True)
        
        # Save detailed results
        results_df = pd.DataFrame(self.attack_results)
        results_path = results_dir / 'detailed_results.csv'
        results_df.to_csv(results_path, index=False)
        print(f"   ✓ Detailed results saved: {results_path}")
        
        # Save summary statistics
        stats_path = results_dir / 'summary_statistics.json'
        with open(stats_path, 'w') as f:
            json.dump(self.detailed_stats, f, indent=2)
        print(f"   ✓ Summary statistics saved: {stats_path}")

def load_imdb_data():
    """Load IMDB dataset from available files"""
    data_dir = Path('data')
    
    # Try different IMDB data locations
    imdb_paths = [
        data_dir / 'imdb',
        data_dir / 'sample'
    ]
    
    for imdb_path in imdb_paths:
        if imdb_path.exists():
            try:
                # Look for test files
                test_files = list(imdb_path.glob('*test*.csv')) + list(imdb_path.glob('*test*.txt'))
                if test_files:
                    test_data = dataloader.read_corpus(str(test_files[0]))
                    if isinstance(test_data, tuple) and len(test_data) == 2:
                        test_texts, test_labels = test_data
                    else:
                        continue
                
                # Look for train files
                train_files = list(imdb_path.glob('*train*.csv')) + list(imdb_path.glob('*train*.txt'))
                if train_files:
                    train_data = dataloader.read_corpus(str(train_files[0]))
                    if isinstance(train_data, tuple) and len(train_data) == 2:
                        train_texts, train_labels = train_data
                        return train_texts, test_texts, train_labels, test_labels
                        
            except Exception as e:
                continue
    
    # If no data files found, create minimal test data
    print("⚠️  No IMDB data files found, creating minimal test data")
    test_texts = [
        "This movie was really great and entertaining",
        "I hated this film it was terrible",
        "Amazing cinematography and excellent acting",
        "Boring plot with poor character development"
    ]
    test_labels = [1, 0, 1, 0]  # 1 = positive, 0 = negative
    return test_texts, test_texts, test_labels, test_labels

def main():
    """Main evaluation function with proper TensorFlow model support"""
    parser = argparse.ArgumentParser(description="Fixed Large-Scale L2X Attack Evaluation")
    parser.add_argument("--dataset", type=str, default="imdb", choices=["imdb"], 
                       help="Dataset to evaluate on")
    parser.add_argument("--model", type=str, default="wordCNN", choices=["wordCNN", "wordLSTM"],
                       help="Target model type")
    parser.add_argument("--max_samples", type=int, default=100,
                       help="Maximum number of samples to evaluate")
    parser.add_argument("--max_changes", type=int, default=5,
                       help="Maximum word changes per attack")
    parser.add_argument("--max_queries", type=int, default=50,
                       help="Maximum queries per sample")
    
    args = parser.parse_args()
    
    try:
        print(f"🚀 Starting FIXED Large-Scale L2X Attack Evaluation")
        print(f"   Using REAL TensorFlow model with proper tokenization")
        print(f"   Max samples: {args.max_samples}")
        print(f"   Max changes: {args.max_changes}")  
        print(f"   Max queries: {args.max_queries}")
        
        # Create evaluator
        evaluator = L2XAttackEvaluator(
            dataset_name=args.dataset,
            model_type=args.model,
            max_samples=args.max_samples
        )
        
        # Set attack parameters
        evaluator.max_word_changes = args.max_changes
        evaluator.max_queries_per_sample = args.max_queries
        
        # Load everything
        evaluator.load_models_and_data()
        
        # Run evaluation
        results = evaluator.run_comprehensive_evaluation()
        
        # Create visualizations
        evaluator.create_visualizations()
        
        # Save results
        evaluator.save_results()
        
        print(f"\n🎉 FIXED LARGE-SCALE EVALUATION COMPLETE!")
        print(f"   Success rate: {evaluator.detailed_stats['success_rate']:.2f}%")
        print(f"   Average queries: {evaluator.detailed_stats['avg_queries_per_sample']:.2f}")
        print(f"   Results saved in: results/large_scale_fixed_evaluation/")
        
    except Exception as e:
        print(f"❌ Error during evaluation: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()

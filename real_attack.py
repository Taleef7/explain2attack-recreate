#!/usr/bin/env python3
"""
Real L2X-Based Attack Implementation

This version implements a proper attack using the actual L2X importance scores
and real text data from your trained models.
"""

import argparse
import glob, os
import numpy as np
import time
import pandas as pd
import json
import random
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

# Import your existing modules
import dataloader
from train_classifier import Model
import criteria

def load_embeddings(embedding_path, max_vocab=50000):
    """Load GloVe embeddings"""
    print(f">> Loading embeddings from: {embedding_path}")
    
    word2idx = {'<PAD>': 0, '<UNK>': 1}
    embeddings = []
    
    # Add zero vectors for PAD and UNK
    embeddings.append(np.zeros(200))  # PAD
    embeddings.append(np.random.normal(0, 0.1, 200))  # UNK
    
    with open(embedding_path, 'r', encoding='utf-8') as f:
        for i, line in enumerate(f):
            if i >= max_vocab - 2:  # Reserve space for PAD and UNK
                break
                
            parts = line.strip().split()
            if len(parts) < 200:
                continue
                
            word = parts[0]
            if word not in word2idx:
                try:
                    vector = np.array([float(x) for x in parts[1:201]])
                    word2idx[word] = len(word2idx)
                    embeddings.append(vector)
                except ValueError:
                    continue
    
    embeddings = np.array(embeddings)
    idx2word = {v: k for k, v in word2idx.items()}
    
    print(f">> Loaded {len(word2idx)} words with {embeddings.shape[1]}D embeddings")
    return word2idx, idx2word, embeddings

def load_target_model(model_path, embedding_path, device):
    """Load the trained target model"""
    print(f">> Loading target model from: {model_path}")
    
    # Create model architecture matching training
    model = Model(
        embedding=embedding_path,  # Pass the path, not the embeddings
        hidden_size=150,
        depth=1,
        dropout=0.3,
        cnn=False,  # LSTM model
        nclasses=2
    )
    
    # Load the trained weights
    checkpoint = torch.load(model_path, map_location=device)
    model.load_state_dict(checkpoint)
    model.to(device)
    model.eval()
    
    print(">> Target model loaded successfully")
    return model

def text_to_indices(text, word2idx, max_length=256):
    """Convert text to word indices"""
    words = text.lower().split()
    indices = []
    
    for word in words:
        if word in word2idx:
            indices.append(word2idx[word])
        else:
            indices.append(word2idx['<UNK>'])
    
    # Pad or truncate to max_length
    if len(indices) < max_length:
        indices.extend([word2idx['<PAD>']] * (max_length - len(indices)))
    else:
        indices = indices[:max_length]
    
    return np.array(indices)

def indices_to_text(indices, idx2word):
    """Convert word indices back to text"""
    words = []
    for idx in indices:
        if idx == 0:  # PAD token
            break
        word = idx2word.get(idx, '<UNK>')
        if word != '<PAD>':
            words.append(word)
    return ' '.join(words)

def predict_sentiment(model, text_indices, device):
    """Predict sentiment for given text indices"""
    with torch.no_grad():
        x = torch.tensor(text_indices).unsqueeze(0).to(device)  # Add batch dimension
        
        # Get embeddings
        emb = model.emb_layer(x)
        emb = model.drop(emb)
        
        # Run through LSTM
        output, hidden = model.encoder(emb)
        
        # Get sentence-level representation (max pooling over time)
        output = torch.max(output, dim=1)[0].squeeze()  # Max pool over sequence length
        
        # Apply dropout and final layer
        output = model.drop(output)
        logits = model.out(output)
        
        # Get probabilities and prediction
        probabilities = torch.softmax(logits, dim=0)
        prediction = torch.argmax(probabilities)
        confidence = torch.max(probabilities)
        
        return prediction.item(), confidence.item(), probabilities.cpu().numpy()

def find_synonyms(word, embeddings, word2idx, idx2word, top_k=10):
    """Find similar words using cosine similarity"""
    if word not in word2idx:
        return []
    
    word_idx = word2idx[word]
    word_vector = embeddings[word_idx]
    
    # Calculate cosine similarities
    similarities = np.dot(embeddings, word_vector) / (
        np.linalg.norm(embeddings, axis=1) * np.linalg.norm(word_vector)
    )
    
    # Get top-k similar words (excluding the word itself)
    similar_indices = np.argsort(similarities)[::-1][1:top_k+1]
    
    synonyms = []
    for idx in similar_indices:
        if similarities[idx] > 0.3:  # Minimum similarity threshold
            synonyms.append((idx2word[idx], similarities[idx]))
    
    return synonyms

def attack_text(original_text, model, l2x_scores, word2idx, idx2word, embeddings, device, max_changes=5):
    """
    Perform adversarial attack on a single text using L2X importance scores
    """
    # Convert text to indices
    original_indices = text_to_indices(original_text, word2idx)
    
    # Get original prediction
    orig_pred, orig_conf, orig_probs = predict_sentiment(model, original_indices, device)
    
    # Get L2X importance scores for this text (use average if multiple samples)
    importance_scores = np.mean(l2x_scores, axis=0)  # Average across samples
    
    # Find words to attack (highest importance, non-padding)
    non_zero_indices = np.where(original_indices != 0)[0]
    word_importance = [(i, importance_scores[i]) for i in non_zero_indices]
    word_importance.sort(key=lambda x: x[1], reverse=True)  # Sort by importance
    
    modified_indices = original_indices.copy()
    changes_made = 0
    query_count = 0
    
    for word_pos, importance in word_importance[:20]:  # Try top 20 important words
        if changes_made >= max_changes:
            break
            
        original_word_idx = original_indices[word_pos]
        original_word = idx2word[original_word_idx]
        
        # Skip padding and unknown tokens
        if original_word in ['<PAD>', '<UNK>']:
            continue
        
        # Find synonyms using our embedding similarity
        synonyms = find_synonyms(original_word, embeddings, word2idx, idx2word, top_k=5)
        
        for synonym, similarity in synonyms:
            if synonym == original_word:
                continue
                
            # Try replacing with synonym
            test_indices = modified_indices.copy()
            test_indices[word_pos] = word2idx[synonym]
            
            # Check prediction
            new_pred, new_conf, new_probs = predict_sentiment(model, test_indices, device)
            query_count += 1
            
            # If we successfully flipped the prediction
            if new_pred != orig_pred:
                modified_indices = test_indices
                changes_made += 1
                print(f"   Changed '{original_word}' -> '{synonym}' (importance: {importance:.3f})")
                break
            
            # If we significantly reduced confidence, keep the change
            elif new_conf < orig_conf - 0.1:
                modified_indices = test_indices
                changes_made += 1
                print(f"   Changed '{original_word}' -> '{synonym}' (confidence drop: {orig_conf-new_conf:.3f})")
                break
    
    # Get final prediction
    final_pred, final_conf, final_probs = predict_sentiment(model, modified_indices, device)
    
    modified_text = indices_to_text(modified_indices, idx2word)
    
    return {
        'original_text': original_text,
        'modified_text': modified_text,
        'original_prediction': orig_pred,
        'final_prediction': final_pred,
        'original_confidence': orig_conf,
        'final_confidence': final_conf,
        'attack_success': orig_pred != final_pred,
        'changes_made': changes_made,
        'query_count': query_count,
        'confidence_drop': orig_conf - final_conf
    }

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--l2x_scores_path", type=str, default="l2x_results/scores_explain-L2X_target_k_20_wordLSTM.npy")
    parser.add_argument("--target_model_path", type=str, required=True)
    parser.add_argument("--attack_data_path", type=str, required=True)
    parser.add_argument("--word_embeddings_path", type=str, required=True)
    parser.add_argument("--attack_samples", type=int, default=20)
    parser.add_argument("--max_changes", type=int, default=5)
    parser.add_argument("--output_dir", type=str, default="results/real_attack_results")
    
    args = parser.parse_args()
    
    print("🔥 Real L2X-Based Adversarial Attack")
    print("=" * 50)
    print(f">> L2X scores: {args.l2x_scores_path}")
    print(f">> Target model: {args.target_model_path}")
    print(f">> Attack data: {args.attack_data_path}")
    print(f">> Samples to attack: {args.attack_samples}")
    
    # Setup device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f">> Using device: {device}")
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Load L2X importance scores
    if not os.path.exists(args.l2x_scores_path):
        print(f"❌ L2X scores not found: {args.l2x_scores_path}")
        print("Available L2X score files:")
        for f in glob.glob("l2x_results/scores_*.npy"):
            print(f"  - {f}")
        return
    
    print(f">> Loading L2X scores...")
    l2x_scores = np.load(args.l2x_scores_path)
    print(f">> L2X scores shape: {l2x_scores.shape}")
    
    # Load embeddings
    word2idx, idx2word, embeddings = load_embeddings(args.word_embeddings_path)
    
    # Load target model
    model = load_target_model(args.target_model_path, args.word_embeddings_path, device)
    
    # Load attack data
    print(f">> Loading attack data...")
    attack_df = pd.read_csv(args.attack_data_path)
    print(f">> Loaded {len(attack_df)} samples")
    
    # Select samples to attack
    attack_samples = attack_df.head(args.attack_samples)
    
    # Perform attacks
    results = []
    successful_attacks = 0
    total_queries = 0
    
    print(f"\n>> Starting attacks on {len(attack_samples)} samples...")
    
    for i, row in attack_samples.iterrows():
        print(f"\n>> Attacking sample {i+1}/{len(attack_samples)}")
        
        original_text = row['text']
        print(f"   Original: {original_text[:100]}...")
        
        # Perform attack
        result = attack_text(
            original_text=original_text,
            model=model,
            l2x_scores=l2x_scores,
            word2idx=word2idx,
            idx2word=idx2word,
            embeddings=embeddings,
            device=device,
            max_changes=args.max_changes
        )
        
        results.append(result)
        
        if result['attack_success']:
            successful_attacks += 1
            print(f"   ✅ SUCCESS: {result['original_prediction']} -> {result['final_prediction']}")
        else:
            print(f"   ❌ FAILED: Prediction remained {result['original_prediction']}")
        
        print(f"   Modified: {result['modified_text'][:100]}...")
        print(f"   Confidence: {result['original_confidence']:.3f} -> {result['final_confidence']:.3f}")
        print(f"   Changes: {result['changes_made']}, Queries: {result['query_count']}")
        
        total_queries += result['query_count']
    
    # Calculate statistics
    success_rate = (successful_attacks / len(results)) * 100
    avg_queries = total_queries / len(results)
    avg_changes = np.mean([r['changes_made'] for r in results])
    avg_conf_drop = np.mean([r['confidence_drop'] for r in results])
    
    print(f"\n🎯 Attack Results Summary:")
    print(f"   Success Rate: {success_rate:.1f}% ({successful_attacks}/{len(results)})")
    print(f"   Average Queries: {avg_queries:.1f}")
    print(f"   Average Changes: {avg_changes:.1f}")
    print(f"   Average Confidence Drop: {avg_conf_drop:.3f}")
    
    # Save results
    results_file = os.path.join(args.output_dir, "attack_results.json")
    with open(results_file, 'w') as f:
        json.dump(results, f, indent=2)
    
    # Save summary
    summary_file = os.path.join(args.output_dir, "attack_summary.txt")
    with open(summary_file, 'w') as f:
        f.write("Real L2X-Based Attack Results\n")
        f.write("=" * 40 + "\n\n")
        f.write(f"Configuration:\n")
        f.write(f"  L2X scores: {args.l2x_scores_path}\n")
        f.write(f"  Target model: {args.target_model_path}\n")
        f.write(f"  Attack data: {args.attack_data_path}\n")
        f.write(f"  Samples attacked: {len(results)}\n")
        f.write(f"  Max changes per sample: {args.max_changes}\n\n")
        
        f.write(f"Results:\n")
        f.write(f"  Success rate: {success_rate:.1f}%\n")
        f.write(f"  Successful attacks: {successful_attacks}/{len(results)}\n")
        f.write(f"  Average queries: {avg_queries:.1f}\n")
        f.write(f"  Average changes: {avg_changes:.1f}\n")
        f.write(f"  Average confidence drop: {avg_conf_drop:.3f}\n\n")
        
        f.write("Individual Results:\n")
        for i, result in enumerate(results):
            status = "SUCCESS" if result['attack_success'] else "FAILED"
            f.write(f"  Sample {i+1}: {status} (queries: {result['query_count']}, "
                   f"changes: {result['changes_made']}, conf_drop: {result['confidence_drop']:.3f})\n")
    
    print(f"\n📁 Results saved to: {args.output_dir}")
    print(f"   - Detailed results: {results_file}")
    print(f"   - Summary: {summary_file}")
    print("\n✅ Real L2X attack completed!")

if __name__ == "__main__":
    main()

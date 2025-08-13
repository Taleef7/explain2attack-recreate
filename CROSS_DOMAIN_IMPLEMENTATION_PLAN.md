# 🎯 Cross-Domain Explain2Attack Implementation Plan

## 📋 **Implementation Steering Document**

This document outlines the correct implementation of the Explain2Attack paper methodology, focusing on **cross-domain transfer learning** and **counter-fitted embeddings**.

---

## 🧠 **Paper's Core Contribution - What We Must Implement**

### **1. Cross-Domain Knowledge Transfer**

```
Source Domain (L2X Training):    Amazon Movie Reviews
Target Domain (Attack Target):   IMDB Movie Reviews

Key Insight: L2X learns TRANSFERABLE patterns of word importance
```

### **2. Counter-Fitted Embeddings**

```
Regular Embeddings:    "good" ≈ ["great", "excellent", "wonderful"]
Counter-Fitted:        "good" ≈ ["bad", "terrible", "awful"]

Key Insight: Antonyms have similar vectors but opposite meanings
```

### **3. Attack Methodology**

```
Step 1: Train L2X on Amazon data → learns word importance patterns
Step 2: Load IMDB target model → victim to attack
Step 3: Use Amazon-trained L2X to explain IMDB text → cross-domain transfer
Step 4: Use counter-fitted embeddings to find antonyms → semantic flips
Step 5: Attack IMDB model with transferred Amazon knowledge
```

---

## 🏗️ **Implementation Architecture**

### **Phase 1: Data Preparation**

```
├── Amazon Reviews (Source Domain)
│   ├── train_texts: For L2X explainer training
│   ├── train_labels: Sentiment labels for L2X training
│   └── Purpose: Learn transferable word importance patterns
│
├── IMDB Reviews (Target Domain)
│   ├── test_texts: For attack evaluation
│   ├── test_labels: Ground truth for evaluation
│   └── Purpose: Target for cross-domain attacks
│
└── Counter-Fitted Embeddings
    ├── File: counter-fitted-vectors.txt
    └── Purpose: Antonym-aware word similarity
```

### **Phase 2: Model Components**

```
├── L2X Explainer (Source Domain)
│   ├── Input: Amazon text → Output: Word importance scores
│   ├── Training: Amazon reviews + sentiment labels
│   └── Goal: Learn domain-agnostic importance patterns
│
├── Target Classifier (Target Domain)
│   ├── Input: IMDB text → Output: Sentiment prediction
│   ├── Training: IMDB reviews (pre-trained)
│   └── Goal: Victim model to attack
│
└── Counter-Fitted Embeddings
    ├── Input: Word → Output: Antonym candidates
    └── Goal: Enable semantic-flipping substitutions
```

### **Phase 3: Attack Pipeline**

```
Cross-Domain Attack Flow:
IMDB Text → Amazon L2X → Importance Scores → Counter-Fitted → Antonyms → IMDB Attack
```

---

## 📝 **Detailed Implementation Steps**

### **Step 1: Source Domain L2X Training**

```python
# File: cross_domain_l2x_trainer.py

class SourceDomainL2XTrainer:
    def __init__(self):
        self.source_domain = "amazon"
        self.l2x_model_path = "models/l2x_amazon_explainer.keras"

    def train_source_l2x(self):
        # 1. Load Amazon movie review data
        amazon_texts, amazon_labels = load_amazon_data()

        # 2. Create L2X explainer architecture
        l2x_model = create_l2x_explainer(vocab_size, embedding_dim, max_len)

        # 3. Train L2X to predict word importance for sentiment
        # Key: This learns TRANSFERABLE patterns
        l2x_model.fit(amazon_texts, amazon_labels, epochs=10)

        # 4. Save trained explainer for cross-domain use
        l2x_model.save(self.l2x_model_path)

        return l2x_model
```

### **Step 2: Target Domain Model Loading**

```python
# File: target_domain_loader.py

class TargetDomainLoader:
    def __init__(self):
        self.target_domain = "imdb"
        self.target_model_path = "models/imdb_classifier.keras"

    def load_target_components(self):
        # 1. Load pre-trained IMDB sentiment classifier
        imdb_model = load_imdb_classifier(self.target_model_path)

        # 2. Load IMDB test data for attack evaluation
        imdb_texts, imdb_labels = load_imdb_test_data()

        # 3. Load vectorizer for IMDB model input format
        vectorizer = load_imdb_vectorizer()

        return imdb_model, imdb_texts, imdb_labels, vectorizer
```

### **Step 3: Counter-Fitted Embeddings**

```python
# File: counter_fitted_embeddings.py

class CounterFittedEmbeddings:
    def __init__(self):
        self.embedding_path = "counter-fitting/word_vectors/counter-fitted-vectors.txt"
        self.embeddings = {}

    def load_counter_fitted_embeddings(self):
        # Load embeddings where antonyms have similar vectors
        with open(self.embedding_path, 'r') as f:
            for line in f:
                parts = line.strip().split()
                word = parts[0]
                vector = np.array([float(x) for x in parts[1:]])
                self.embeddings[word] = vector

    def find_antonym_candidates(self, word, top_k=10):
        # In counter-fitted space, high similarity often means antonym!
        if word.lower() not in self.embeddings:
            return []

        target_vector = self.embeddings[word.lower()]
        similarities = []

        for other_word, other_vector in self.embeddings.items():
            if other_word != word.lower():
                sim = cosine_similarity(target_vector, other_vector)
                similarities.append((other_word, sim))

        # Sort by similarity (high similarity = likely antonym in counter-fitted space)
        similarities.sort(key=lambda x: x[1], reverse=True)
        return similarities[:top_k]
```

### **Step 4: Cross-Domain Attack Engine**

```python
# File: cross_domain_attack_engine.py

class CrossDomainAttackEngine:
    def __init__(self):
        self.source_l2x = None          # Amazon-trained L2X
        self.target_model = None        # IMDB classifier
        self.counter_fitted = None      # Counter-fitted embeddings
        self.vectorizer = None          # IMDB vectorizer

    def setup_attack_components(self):
        # Load all necessary components
        self.source_l2x = load_source_l2x("models/l2x_amazon_explainer.keras")
        self.target_model, self.target_data, self.vectorizer = load_target_components()
        self.counter_fitted = CounterFittedEmbeddings()

    def cross_domain_attack_single(self, imdb_text, true_label):
        """
        Core cross-domain attack algorithm
        """
        # Step 1: Get original IMDB model prediction
        X_orig = self.vectorizer.transform([imdb_text])
        orig_pred = self.target_model.predict(X_orig)[0]
        orig_conf = max(self.target_model.predict_proba(X_orig)[0])

        # Step 2: Use Amazon-trained L2X to explain IMDB text
        # THIS IS THE KEY CROSS-DOMAIN TRANSFER!
        word_importance = self.source_l2x.explain(imdb_text)

        # Step 3: Rank words by Amazon-learned importance patterns
        words = imdb_text.split()
        word_scores = list(zip(words, word_importance[:len(words)]))
        word_scores.sort(key=lambda x: x[1], reverse=True)

        # Step 4: Attack using counter-fitted embeddings
        current_text = imdb_text
        substitutions = []
        queries_used = 1

        for word, importance in word_scores[:10]:  # Try top 10 important words

            # Find antonym candidates using counter-fitted embeddings
            antonym_candidates = self.counter_fitted.find_antonym_candidates(word)

            for antonym, similarity in antonym_candidates[:5]:  # Try top 5 antonyms

                # Create modified text with antonym substitution
                modified_text = current_text.replace(word, antonym)

                # Test on IMDB model
                X_mod = self.vectorizer.transform([modified_text])
                new_pred = self.target_model.predict(X_mod)[0]
                new_conf = max(self.target_model.predict_proba(X_mod)[0])

                queries_used += 1

                # Check if cross-domain attack succeeded
                if new_pred != orig_pred:
                    return {
                        'success': True,
                        'cross_domain_transfer': True,
                        'source_domain': 'amazon',
                        'target_domain': 'imdb',
                        'original_text': imdb_text,
                        'modified_text': modified_text,
                        'original_prediction': orig_pred,
                        'new_prediction': new_pred,
                        'substitutions': substitutions + [(word, antonym)],
                        'queries_used': queries_used,
                        'transfer_learning_used': True
                    }

                # Keep beneficial changes
                if new_conf < orig_conf - 0.05:
                    current_text = modified_text
                    substitutions.append((word, antonym))
                    break

        return {
            'success': False,
            'cross_domain_transfer': True,
            'source_domain': 'amazon',
            'target_domain': 'imdb',
            'original_text': imdb_text,
            'modified_text': current_text,
            'substitutions': substitutions,
            'queries_used': queries_used
        }
```

---

## 📊 **Evaluation Methodology**

### **Metrics to Track**

```python
cross_domain_metrics = {
    'transfer_success_rate': 0.0,      # % attacks using transferred knowledge
    'amazon_to_imdb_rate': 0.0,        # Specific transfer rate
    'counter_fitted_effectiveness': 0.0, # Antonym substitution success
    'queries_per_attack': 0.0,         # Efficiency metric
    'semantic_preservation': 0.0,      # Meaning preservation
    'domain_adaptation_score': 0.0     # How well Amazon→IMDB works
}
```

### **Expected Results (Paper Baselines)**

```python
paper_expectations = {
    'cross_domain_success_rate': '25-35%',  # Lower than same-domain
    'transfer_effectiveness': 'Significant improvement over random',
    'counter_fitted_benefit': '10-15% improvement over regular embeddings',
    'domain_generalization': 'Amazon patterns transfer to IMDB'
}
```

---

## 🎯 **Implementation Priority**

### **Phase 1: Foundation (Week 1)**

- [ ] Implement `CounterFittedEmbeddings` class
- [ ] Create `SourceDomainL2XTrainer` for Amazon data
- [ ] Set up `TargetDomainLoader` for IMDB data
- [ ] Verify data loading and model compatibility

### **Phase 2: Core Attack (Week 2)**

- [ ] Implement `CrossDomainAttackEngine`
- [ ] Build cross-domain attack algorithm
- [ ] Add transfer learning evaluation metrics
- [ ] Test on small dataset samples

### **Phase 3: Evaluation (Week 3)**

- [ ] Large-scale cross-domain evaluation
- [ ] Compare against paper baselines
- [ ] Generate comprehensive reports
- [ ] Validate transfer learning effectiveness

---

## 🚨 **Critical Success Factors**

### **1. Correct Counter-Fitted Usage**

```
✅ DO: Use counter-fitted embeddings for antonym finding
❌ DON'T: Use regular GloVe embeddings for synonym finding
```

### **2. True Cross-Domain Transfer**

```
✅ DO: Train L2X on Amazon, attack IMDB models
❌ DON'T: Train and test on same domain (IMDB→IMDB)
```

### **3. Transfer Learning Validation**

```
✅ DO: Measure Amazon→IMDB knowledge transfer effectiveness
❌ DON'T: Just measure overall attack success rate
```

### **4. Paper-Consistent Evaluation**

```
✅ DO: Compare cross-domain vs same-domain performance
❌ DON'T: Only report single-domain metrics
```

---

## 📁 **File Structure Plan**

```
cross_domain_explain2attack/
├── data_loaders/
│   ├── amazon_loader.py          # Source domain data
│   ├── imdb_loader.py            # Target domain data
│   └── data_utils.py             # Common utilities
├── models/
│   ├── source_l2x_trainer.py     # Amazon L2X training
│   ├── target_model_loader.py    # IMDB model loading
│   └── model_utils.py            # Model utilities
├── embeddings/
│   ├── counter_fitted_handler.py # Counter-fitted embeddings
│   └── embedding_utils.py        # Embedding utilities
├── attack/
│   ├── cross_domain_engine.py    # Main attack engine
│   ├── attack_evaluator.py       # Evaluation metrics
│   └── attack_utils.py           # Attack utilities
├── evaluation/
│   ├── transfer_metrics.py       # Transfer learning metrics
│   ├── paper_comparison.py       # Paper baseline comparison
│   └── visualization.py          # Result visualization
└── main_cross_domain_attack.py   # Main execution script
```

---

## 🎉 **Success Criteria**

### **Technical Validation**

- [ ] L2X successfully trains on Amazon data
- [ ] Amazon-trained L2X explains IMDB text correctly
- [ ] Counter-fitted embeddings find meaningful antonyms
- [ ] Cross-domain attacks achieve >20% success rate
- [ ] Transfer learning measurably improves attack effectiveness

### **Paper Replication**

- [ ] Results match paper's cross-domain methodology
- [ ] Amazon→IMDB transfer demonstrates effectiveness
- [ ] Counter-fitted embeddings show advantage over regular embeddings
- [ ] Evaluation metrics align with paper's reported baselines

### **Implementation Quality**

- [ ] Clean, modular code structure
- [ ] Comprehensive evaluation dashboard
- [ ] Clear documentation of transfer learning process
- [ ] Reproducible results with statistical significance

---

This implementation plan ensures we build the **correct** Explain2Attack system that truly demonstrates cross-domain knowledge transfer and counter-fitted embedding effectiveness as described in the original paper.

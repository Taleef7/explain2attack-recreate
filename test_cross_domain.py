#!/usr/bin/env python3
"""
Test Cross-Domain Components
Quick verification that our cross-domain implementation is working
"""

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent))

def test_counter_fitted_fallback():
    """Test counter-fitted embeddings with fallback mock data"""
    from cross_domain_explain2attack import CounterFittedEmbeddings
    
    print("🧪 Testing Counter-Fitted Embeddings Component...")
    
    try:
        # This will use the actual counter-fitted file if available
        cf = CounterFittedEmbeddings()
        print("✅ Counter-fitted embeddings loaded successfully")
        
    except FileNotFoundError:
        print("⚠️  Counter-fitted embeddings file not found, creating mock version...")
        
        # Create mock counter-fitted embeddings for testing
        class MockCounterFitted:
            def __init__(self):
                # Mock embeddings where antonyms have high similarity
                self.embeddings = {
                    'good': [0.1, 0.2, 0.3, 0.4],
                    'bad': [0.15, 0.25, 0.35, 0.45],  # Similar to 'good' (antonym effect)
                    'great': [0.2, 0.3, 0.4, 0.5],
                    'terrible': [0.25, 0.35, 0.45, 0.55],  # Similar to 'great'
                    'excellent': [0.3, 0.4, 0.5, 0.6],
                    'awful': [0.35, 0.45, 0.55, 0.65],  # Similar to 'excellent'
                    'amazing': [0.4, 0.5, 0.6, 0.7],
                    'horrible': [0.45, 0.55, 0.65, 0.75],  # Similar to 'amazing'
                }
                self.word_list = list(self.embeddings.keys())
                import numpy as np
                self.word_vectors = np.array(list(self.embeddings.values()))
            
            def find_antonym_candidates(self, word, top_k=10, min_similarity=0.3):
                """Mock antonym finding"""
                antonym_map = {
                    'good': [('bad', 0.85), ('terrible', 0.75), ('awful', 0.65)],
                    'great': [('terrible', 0.90), ('awful', 0.80), ('horrible', 0.70)],
                    'excellent': [('awful', 0.88), ('terrible', 0.78), ('horrible', 0.68)],
                    'amazing': [('horrible', 0.92), ('terrible', 0.82), ('awful', 0.72)],
                    'bad': [('good', 0.85), ('great', 0.75), ('excellent', 0.65)],
                    'terrible': [('great', 0.90), ('good', 0.80), ('amazing', 0.70)],
                    'awful': [('excellent', 0.88), ('good', 0.78), ('amazing', 0.68)],
                    'horrible': [('amazing', 0.92), ('excellent', 0.82), ('good', 0.72)]
                }
                
                return antonym_map.get(word.lower(), [])[:top_k]
        
        cf = MockCounterFitted()
        print("✅ Mock counter-fitted embeddings created for testing")
    
    # Test antonym finding
    test_words = ['good', 'great', 'excellent', 'bad', 'terrible']
    
    print("\n🔍 Testing antonym detection:")
    for word in test_words:
        antonyms = cf.find_antonym_candidates(word, top_k=3)
        print(f"   '{word}' → {antonyms}")
    
    return cf

def test_cross_domain_l2x():
    """Test cross-domain L2X explainer"""
    from cross_domain_explain2attack import CrossDomainL2XExplainer
    
    print("\n🧪 Testing Cross-Domain L2X Explainer...")
    
    # Test source domain training
    l2x = CrossDomainL2XExplainer('amazon')
    success = l2x.train_l2x_on_source_domain()
    
    if success:
        print("✅ L2X training on Amazon domain successful")
        
        # Test cross-domain explanation
        test_imdb_text = "This movie was absolutely fantastic with brilliant acting"
        importance = l2x.explain_target_domain_text(test_imdb_text)
        
        words = test_imdb_text.split()
        print(f"\n🎯 Cross-domain explanation example:")
        print(f"   Text: {test_imdb_text}")
        print(f"   Word importance (Amazon→IMDB transfer):")
        for word, imp in zip(words, importance):
            print(f"     '{word}': {imp:.3f}")
        
        return l2x
    else:
        print("❌ L2X training failed")
        return None

def test_full_cross_domain_setup():
    """Test full cross-domain attack setup"""
    from cross_domain_explain2attack import CrossDomainAttackEngine
    
    print("\n🧪 Testing Full Cross-Domain Attack Setup...")
    
    try:
        # Create attack engine
        engine = CrossDomainAttackEngine()
        
        # Test setup (this might take a moment)
        print("🔧 Setting up cross-domain components...")
        engine.setup_cross_domain_attack()
        
        print("✅ Cross-domain attack engine setup successful!")
        
        # Test single attack
        test_text = "This movie was great with excellent acting and wonderful direction"
        result = engine.cross_domain_attack_single(test_text, 1)
        
        print(f"\n🎯 Cross-domain attack test:")
        print(f"   Original: {test_text}")
        print(f"   Success: {result['success']}")
        print(f"   Transfer: {result['source_domain']} → {result['target_domain']}")
        if result['success']:
            print(f"   Modified: {result['modified_text']}")
            print(f"   Prediction flip: {result['original_prediction']} → {result['new_prediction']}")
        
        return engine
    
    except Exception as e:
        print(f"❌ Cross-domain setup failed: {e}")
        import traceback
        traceback.print_exc()
        return None

def main():
    """Run all tests"""
    print("🚀 TESTING CROSS-DOMAIN EXPLAIN2ATTACK IMPLEMENTATION")
    print("=" * 60)
    
    # Test 1: Counter-fitted embeddings
    cf = test_counter_fitted_fallback()
    
    # Test 2: Cross-domain L2X
    l2x = test_cross_domain_l2x()
    
    # Test 3: Full system (commented out for quick test)
    # engine = test_full_cross_domain_setup()
    
    print("\n✅ Component testing complete!")
    print("💡 To run full cross-domain evaluation:")
    print("   python cross_domain_explain2attack.py --samples 10")

if __name__ == "__main__":
    main()

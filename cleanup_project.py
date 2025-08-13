#!/usr/bin/env python3
"""
Project Cleanup Tool

Removes unnecessary files and keeps only essential components for the L2X attack.
"""

import os
import shutil
from pathlib import Path

def cleanup_project():
    """Remove unnecessary files and keep only essential components"""
    
    print("🧹 CLEANING UP PROJECT...")
    print("=" * 50)
    
    # Files to remove (redundant, test, or obsolete files)
    files_to_remove = [
        # Test files
        "test_basic.py",
        "test_environment.py", 
        "test_logging.py",
        "test_setup.py",
        "test_simple_logging.py",
        
        # Redundant implementation files
        "analyze_explain2attack.py",
        "attack_classification.py",  # Keep only attack_classification_fixed.py
        "complete_implementation.py",
        "modern_explain2attack.py",
        "setup_explain2attack.py",
        
        # Debug and development files
        "debug_model.py",
        "playground.py",
        "quick_status.py",
        "interactive_demo.py",  # Redundant with simple_viewer.py
        
        # Log files
        "l2x_training.log",
        "model_training.log", 
        "simple_test.log",
        "test_logging.log",
        
        # Documentation files (keeping main ones)
        "COMPLETE_IMPLEMENTATION_GUIDE.md",
        "IMPLEMENTATION_GUIDE.md",
        "IMPLEMENTATION_SUMMARY.md",
        "PROJECT_STATUS.md",
        
        # Other files
        "checkpoint_manager.py",  # Not needed for final implementation
        "download_assets.py",     # One-time use
        "run_l2x.sh",            # Windows environment
        "attack_verification_results.png",  # Will be generated dynamically
    ]
    
    # Directories to remove
    dirs_to_remove = [
        "__pycache__",
        "pytorch_cache", 
        "tf_cache",
        "checkpoints",  # Will be recreated as needed
    ]
    
    removed_files = []
    removed_dirs = []
    
    # Remove files
    for file_name in files_to_remove:
        file_path = Path(file_name)
        if file_path.exists():
            try:
                file_path.unlink()
                removed_files.append(file_name)
                print(f"✅ Removed file: {file_name}")
            except Exception as e:
                print(f"❌ Failed to remove {file_name}: {e}")
    
    # Remove directories
    for dir_name in dirs_to_remove:
        dir_path = Path(dir_name)
        if dir_path.exists() and dir_path.is_dir():
            try:
                shutil.rmtree(dir_path)
                removed_dirs.append(dir_name)
                print(f"✅ Removed directory: {dir_name}")
            except Exception as e:
                print(f"❌ Failed to remove {dir_name}: {e}")
    
    print(f"\n📊 CLEANUP SUMMARY:")
    print(f"   Files removed: {len(removed_files)}")
    print(f"   Directories removed: {len(removed_dirs)}")
    
    # Show essential files that remain
    essential_files = [
        "real_attack.py",           # Main attack implementation
        "attack_classification_fixed.py", # Fixed attack classification
        "train_classifier.py",     # Model training
        "verify_attack.py",        # Attack verification  
        "simple_viewer.py",        # Results viewing
        "demo_attack.py",          # Dashboard (will be updated)
        "criteria.py",             # Attack criteria
        "dataloader.py",           # Data loading
        "modules.py",              # Core modules
        "requirements.txt",        # Dependencies
        "README.md",               # Documentation
    ]
    
    print(f"\n✅ ESSENTIAL FILES PRESERVED:")
    for file_name in essential_files:
        if Path(file_name).exists():
            print(f"   ✓ {file_name}")
        else:
            print(f"   ❌ {file_name} (missing)")
    
    print(f"\n🎯 PROJECT CLEANED SUCCESSFULLY!")
    print("Only essential files for L2X attack remain.")

if __name__ == "__main__":
    cleanup_project()

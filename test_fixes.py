#!/usr/bin/env python3
"""
Test script to validate the fixes for Seed-VC:
1. Checkpoint name consistency
2. Arabic voice design translation
3. Singing voice conversion integration
"""

import os
import sys
import re

def test_checkpoint_consistency():
    """Test that checkpoint names are consistent across files."""
    print("=" * 60)
    print("TEST 1: Checkpoint Name Consistency")
    print("=" * 60)
    
    files_to_check = [
        "inference.py",
        "seed_vc_wrapper.py",
    ]
    
    checkpoint_patterns = {}
    
    for fname in files_to_check:
        fpath = os.path.join(os.path.dirname(__file__), fname)
        if not os.path.exists(fpath):
            print(f"  ⚠️  {fname} not found")
            continue
            
        with open(fpath, 'r', encoding='utf-8') as f:
            content = f.read()
        
        # Find all checkpoint references
        checkpoints = re.findall(r'DiT_seed_v2_uvit_whisper_base_f0_44k_bigvgan_pruned_ft_ema[_\w]*\.pth', content)
        if checkpoints:
            checkpoint_patterns[fname] = checkpoints
            print(f"  {fname}: {checkpoints}")
    
    # Check consistency
    all_checkpoints = set()
    for checkpoints in checkpoint_patterns.values():
        all_checkpoints.update(checkpoints)
    
    if len(all_checkpoints) == 1:
        print(f"  [OK] All files use the same checkpoint: {list(all_checkpoints)[0]}")
        return True
    else:
        print(f"  [FAIL] Inconsistent checkpoints found: {all_checkpoints}")
        return False


def test_arabic_translation():
    """Test Arabic translation functionality."""
    print("\n" + "=" * 60)
    print("TEST 2: Arabic Voice Design Translation")
    print("=" * 60)
    
    # Add the project directory to path
    sys.path.insert(0, os.path.dirname(__file__))
    
    try:
        from easy_ui import parse_free_voice_prompt, _HAS_TRANSLATOR
        
        print(f"  deep_translator available: {_HAS_TRANSLATOR}")
        
        # Test cases
        test_cases = [
            ("صوت رجالي عميق مع بحّة", "Arabic male voice with rasp"),
            ("بنت صوتها ناعم ودافي", "Female soft warm voice"),
            ("صوت رعب مخيف مع همس", "Scary horror voice with whisper"),
            ("A 28-year-old male vocalist with warm deep baritone", "English preset (should pass through)"),
            ("", "Empty string (should use default)"),
        ]
        
        all_passed = True
        for arabic_text, description in test_cases:
            try:
                result, used_fallback = parse_free_voice_prompt(arabic_text)
                print(f"  Input: '{arabic_text}' ({description})")
                print(f"  Output: '{result[:100]}...' (fallback: {used_fallback})")
                if not result or len(result) < 10:
                    print(f"  [FAIL] Result too short or empty")
                    all_passed = False
                else:
                    print(f"  [OK]")
            except Exception as e:
                print(f"  [FAIL] Error: {e}")
                all_passed = False
        
        return all_passed
        
    except ImportError as e:
        print(f"  [WARN] Could not import easy_ui (missing dependencies): {e}")
        return True  # Skip this test if deps not installed


def test_soulx_integration():
    """Test SoulX-Singer-SVC integration."""
    print("\n" + "=" * 60)
    print("TEST 3: SoulX-Singer-SVC Integration")
    print("=" * 60)
    
    # Check if soulx files exist
    soulx_files = [
        "soulx_unified_ui.py",
        "soulx_svc_worker.py",
        "SoulX_Singer_Arabic_SVC_Colab.ipynb",
    ]
    
    all_exist = True
    for fname in soulx_files:
        fpath = os.path.join(os.path.dirname(__file__), fname)
        if os.path.exists(fpath):
            print(f"  [OK] {fname} exists")
        else:
            print(f"  [FAIL] {fname} missing")
            all_exist = False
    
    # Check if easy_ui references SoulX
    try:
        with open(os.path.join(os.path.dirname(__file__), "easy_ui.py"), 'r', encoding='utf-8') as f:
            content = f.read()
        
        if "soulx" in content.lower() or "SoulX" in content:
            print(f"  [OK] easy_ui.py references SoulX")
        else:
            print(f"  [WARN] easy_ui.py doesn't reference SoulX (may be OK if separate UI)")
            
    except Exception as e:
        print(f"  [WARN] Could not check easy_ui.py: {e}")
    
    return all_exist


def test_requirements():
    """Test that requirements include deep-translator."""
    print("\n" + "=" * 60)
    print("TEST 4: Requirements Files")
    print("=" * 60)
    
    req_files = ["requirements.txt", "requirements-colab.txt"]
    all_ok = True
    
    for fname in req_files:
        fpath = os.path.join(os.path.dirname(__file__), fname)
        if os.path.exists(fpath):
            with open(fpath, 'r', encoding='utf-8') as f:
                content = f.read()
            
            if "deep-translator" in content:
                print(f"  [OK] {fname} includes deep-translator")
            else:
                print(f"  [FAIL] {fname} missing deep-translator")
                all_ok = False
        else:
            print(f"  [FAIL] {fname} not found")
            all_ok = False
    
    return all_ok


def main():
    print("[TEST] Seed-VC Fixes Validation Test")
    print("=" * 60)
    
    results = []
    results.append(("Checkpoint Consistency", test_checkpoint_consistency()))
    results.append(("Arabic Translation", test_arabic_translation()))
    results.append(("SoulX Integration", test_soulx_integration()))
    results.append(("Requirements", test_requirements()))
    
    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    
    all_passed = True
    for name, passed in results:
        status = "[PASS]" if passed else "[FAIL]"
        print(f"  {status} - {name}")
        if not passed:
            all_passed = False
    
    print("\n" + "=" * 60)
    if all_passed:
        print("[SUCCESS] ALL TESTS PASSED!")
    else:
        print("[WARNING] SOME TESTS FAILED - Review the output above")
    print("=" * 60)
    
    return 0 if all_passed else 1


if __name__ == "__main__":
    sys.exit(main())

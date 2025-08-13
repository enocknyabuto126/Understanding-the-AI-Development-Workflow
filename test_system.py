"""
Test Script for Hospital Readmission Prediction System
Simple demonstration of the system's capabilities
"""

import sys
import os

# Add the current directory to Python path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from hospital_readmission_prediction import HospitalReadmissionPredictor

def test_basic_functionality():
    """Test the basic functionality of the prediction system."""
    print("Testing Hospital Readmission Prediction System...")
    print("=" * 60)
    
    try:
        # Initialize predictor
        predictor = HospitalReadmissionPredictor(random_state=42)
        print("✓ Predictor initialized successfully")
        
        # Generate small dataset for testing
        df = predictor.generate_synthetic_data(n_samples=100)
        print("✓ Synthetic data generated successfully")
        
        # Preprocess data
        X, y = predictor.preprocess_data(df)
        print("✓ Data preprocessing completed successfully")
        
        # Split data
        X_train, X_val, X_test, y_train, y_val, y_test = predictor.split_data(X, y)
        print("✓ Data splitting completed successfully")
        
        # Train model
        model = predictor.train_model(X_train, y_train, X_val, y_val)
        print("✓ Model training completed successfully")
        
        # Evaluate model
        results = predictor.evaluate_model(X_test, y_test)
        print("✓ Model evaluation completed successfully")
        
        # Get feature importance
        importance = predictor.get_feature_importance()
        print("✓ Feature importance analysis completed successfully")
        
        # Test concept drift detection
        new_data_sample = X_test.sample(n=10, random_state=123)
        drift_results = predictor.detect_concept_drift(new_data_sample)
        print("✓ Concept drift detection completed successfully")
        
        print("\n" + "=" * 60)
        print("🎉 ALL TESTS PASSED SUCCESSFULLY!")
        print("=" * 60)
        
        return True
        
    except Exception as e:
        print(f"\n❌ TEST FAILED: {str(e)}")
        print("Please check the error and ensure all dependencies are installed.")
        return False

def test_quick_demo():
    """Quick demonstration with minimal output."""
    print("Quick Demo: Hospital Readmission Prediction")
    print("-" * 40)
    
    try:
        predictor = HospitalReadmissionPredictor(random_state=42)
        
        # Generate and process data
        df = predictor.generate_synthetic_data(n_samples=200)
        X, y = predictor.preprocess_data(df)
        
        # Quick train and evaluate
        X_train, X_val, X_test, y_train, y_val, y_test = predictor.split_data(X, y)
        model = predictor.train_model(X_train, y_train, X_val, y_val)
        results = predictor.evaluate_model(X_test, y_test)
        
        print(f"✓ Model trained and evaluated successfully")
        print(f"✓ F1-Score: {results['f1_score']:.3f}")
        print(f"✓ AUC-ROC: {results['auc_roc']:.3f}")
        
        return True
        
    except Exception as e:
        print(f"❌ Demo failed: {str(e)}")
        return False

if __name__ == "__main__":
    print("Hospital Readmission Prediction System - Test Suite")
    print("=" * 60)
    
    # Check if user wants quick demo or full test
    if len(sys.argv) > 1 and sys.argv[1] == "--quick":
        success = test_quick_demo()
    else:
        success = test_basic_functionality()
    
    if success:
        print("\n✅ System is working correctly!")
        print("You can now run the full system with: python hospital_readmission_prediction.py")
    else:
        print("\n❌ System test failed. Please check the error messages above.")
        sys.exit(1)

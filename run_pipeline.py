"""
SmartContainer Risk Engine v2 — One-click pipeline
Run: python run_pipeline.py
"""
import os, sys, subprocess

BASE = os.path.dirname(os.path.abspath(__file__))

def run(script, label):
    print(f"\n{'-'*50}\n>  {label}\n{'-'*50}")
    r = subprocess.run([sys.executable, os.path.join(BASE, 'src', script)], cwd=BASE)
    if r.returncode != 0:
        print(f"\n[X] {label} failed. Exiting.")
        sys.exit(1)
    print(f"[OK] {label} complete.")

print("=" * 50)
print("  SmartContainer Risk Engine v2 — Full Pipeline")
print("=" * 50)

run('train.py',   'Step 1: Training Model')
run('predict.py', 'Step 2: Batch Prediction on Real-Time Data')

print("""
==================================================
  [OK] Pipeline Complete!                           
                                                  
  Outputs:                                        
    outputs/predictions.csv                       
    outputs/evaluation_report.txt                 
    outputs/evaluation_report_realtime.txt        
    outputs/feature_importance.png                
    outputs/confusion_matrix_train.png            
    outputs/confusion_matrix_realtime.png         
    outputs/risk_distribution.png                 
                                                  
  To launch Flask dashboard:                      
    python dashboard/app.py                       
    -> http://localhost:5000                       
                                                  
  To launch FastAPI:                              
    uvicorn api.main:app --port 8000              
    -> http://localhost:8000/docs                  
==================================================
""")

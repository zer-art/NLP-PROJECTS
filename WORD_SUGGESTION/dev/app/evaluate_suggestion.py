
import time
import pandas as pd
import numpy as np
try:
    import suggest
except ImportError:
    import sys
    sys.path.append('.')
    import suggest

def evaluate():
    test_cases = {
        "aple": "apple",
        "helllo": "hello",
        "worl": "world",
        "speling": "spelling",
        "thier": "their",
        "recieve": "receive",
        "brids": "birds",
        "whales": "whales",
        "mobyy": "moby",
        "captian": "captain"
    }
    
    print(f"Evaluating on {len(test_cases)} test cases...")
    
    top1_correct = 0
    top3_correct = 0
    latencies = []
    
    results = []

    for typo, correct in test_cases.items():
        start_time = time.time()
        try:
            suggestions_df = suggest.autocorrect(typo)
            suggestions = suggestions_df['word'].tolist()
        except Exception as e:
            print(f"Error processing '{typo}': {e}")
            suggestions = []
        
        end_time = time.time()
        latencies.append(end_time - start_time)
        
        # Check Top-1
        if suggestions and suggestions[0] == correct:
            top1_correct += 1
            
        # Check Top-3
        if correct in suggestions[:3]:
            top3_correct += 1
            
        results.append({
            "Input": typo,
            "Target": correct,
            "Top-3 Suggestions": suggestions[:3],
            "Correct in Top-3": correct in suggestions[:3]
        })

    avg_latency = np.mean(latencies) * 1000 # ms
    top1_acc = top1_correct / len(test_cases)
    top3_acc = top3_correct / len(test_cases)
    
    print("\n--- Evaluation Results ---")
    print(f"Top-1 Accuracy: {top1_acc*100:.2f}%")
    print(f"Top-3 Accuracy: {top3_acc*100:.2f}%")
    print(f"Average Latency: {avg_latency:.2f} ms")
    
    print("\nDetailed Results:")
    for res in results:
        print(f"In: {res['Input']} -> Out: {res['Top-3 Suggestions']} | Found: {res['Correct in Top-3']}")

if __name__ == "__main__":
    evaluate()

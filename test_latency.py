import requests
import time
import csv
import matplotlib.pyplot as plt
import numpy as np

# Test cases: 2 fake news, 2 real news
TEST_CASES = [
    {"label": "fake", "text": "Breaking: Scientists discover that the moon is made of cheese!"},
    {"label": "fake", "text": "Exclusive: Government to replace all water with soda by 2026."},
    {"label": "real", "text": "It is often very hot during the summer months in Australia."},
    {"label": "real", "text": "It is often very cold during the summer months in Greenland."},
]

API_URL = "http://ece444pra5-env.eba-kypvtgwr.us-east-2.elasticbeanstalk.com/predict"  # Change to your deployed URL if needed
N_CALLS = 100
CSV_FILE = "latency_results.csv"


def run_latency_tests():
    all_results = []
    for idx, case in enumerate(TEST_CASES):
        case_times = []
        for i in range(N_CALLS):
            start = time.time()
            resp = requests.post(API_URL, json={"message": case["text"]})
            end = time.time()
            latency = end - start
            case_times.append(latency)
            all_results.append({
                "test_case": idx + 1,
                "label": case["label"],
                "text": case["text"],
                "call_num": i + 1,
                "latency": latency,
                "status_code": resp.status_code,
                "response": resp.json() if resp.headers.get("content-type", "").startswith("application/json") else resp.text,
            })
        print(f"Test case {idx+1} ({case['label']}): avg latency = {np.mean(case_times):.4f}s")
    # Write to CSV
    with open(CSV_FILE, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=all_results[0].keys())
        writer.writeheader()
        writer.writerows(all_results)
    print(f"Results written to {CSV_FILE}")
    return all_results

def plot_results(csv_file=CSV_FILE):
    import pandas as pd
    df = pd.read_csv(csv_file)
    plt.figure(figsize=(10, 6))
    box = plt.boxplot([
        df[df["test_case"] == i]["latency"] for i in range(1, 5)
    ], labels=[f"Case {i}" for i in range(1, 5)], patch_artist=True)
    plt.ylabel("Latency (seconds)")
    plt.title("API Latency per Test Case (100 calls each)")
    plt.grid(True, axis='y')
    # Show average latency per case
    for i in range(1, 5):
        avg = df[df["test_case"] == i]["latency"].mean()
        plt.text(i, box['medians'][i-1].get_ydata()[0], f"Avg: {avg:.4f}s", ha='center', va='bottom', fontsize=12, color='Black')
    plt.savefig("latency_boxplot.png")
    print("Boxplot saved as latency_boxplot.png")

def main():
    run_latency_tests()
    plot_results()

if __name__ == "__main__":
    main()

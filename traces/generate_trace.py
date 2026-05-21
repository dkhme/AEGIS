"""
Synthetic Poisson Trace Generator for Heterogeneous Co-Scheduling.

Generates the 24-hour mixed-workload trace (50:50 Dilithium/BN254 mixture)
with polynomial degrees sampled uniformly in [64, 512] at an aggregate 
arrival rate of lambda = 4096 req/s, as described in Section 7.4.
"""
import numpy as np
import argparse
import csv
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

def generate_trace(duration_seconds, arrival_rate, output_file):
    """
    Generates a Poisson arrival trace with 50:50 workload mixtures.
    """
    logging.info(f"Generating Poisson trace: lambda={arrival_rate}/s, duration={duration_seconds}s")
    
    total_expected_requests = duration_seconds * arrival_rate
    
    # Generate inter-arrival times exponentially distributed
    inter_arrivals = np.random.exponential(1.0 / arrival_rate, int(total_expected_requests * 1.05))
    arrival_times = np.cumsum(inter_arrivals)
    
    # Filter to exact duration
    arrival_times = arrival_times[arrival_times <= duration_seconds]
    actual_requests = len(arrival_times)
    
    # Workload types (0 = Dilithium (3-limb), 1 = BN254 (4-limb))
    workload_types = np.random.choice(["3-limb", "4-limb"], size=actual_requests, p=[0.5, 0.5])
    
    # Degrees uniformly sampled in [64, 512]
    degrees = np.random.randint(64, 513, size=actual_requests)
    
    logging.info(f"Writing {actual_requests} events to {output_file}...")
    with open(output_file, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(["arrival_time", "workload_class", "degree"])
        for i in range(actual_requests):
            writer.writerow([f"{arrival_times[i]:.6f}", workload_types[i], degrees[i]])
            
    logging.info("Trace generation complete.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate Heterogeneous Poisson Trace")
    parser.add_argument("--duration", type=int, default=10, help="Trace duration in seconds")
    parser.add_argument("--rate", type=int, default=4096, help="Arrival rate (lambda)")
    parser.add_argument("--out", type=str, default="workload_trace.csv", help="Output CSV file")
    
    args = parser.parse_args()
    generate_trace(args.duration, args.rate, args.out)

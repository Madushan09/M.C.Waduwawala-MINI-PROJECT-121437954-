import pandas as pd
import simpy
import matplotlib.pyplot as plt
import statistics

# ==============================
# Load dataset 
# ==============================
df = pd.read_csv("Kandy Clothing Shop dataset.csv")

# Data preprocessing
df['Date'] = pd.to_datetime(df['Date'], format='%m/%d/%Y')
df['ArrivalTime'] = df['ArrivalTime'].astype(str).str.strip()
df['DateTime'] = pd.to_datetime(
    df['Date'].dt.strftime('%Y-%m-%d') + ' ' + df['ArrivalTime'],
    format='%Y-%m-%d %H:%M'
)

df['ServiceMin'] = pd.to_numeric(df['ServiceMin'], errors='coerce')
df = df.dropna(subset=['DateTime', 'ServiceMin'])
df = df[df['ServiceMin'] > 0]
df = df.sort_values(['Date', 'DateTime']).reset_index(drop=True)

NUM_COUNTERS = 4

# ==============================
# Simulation Class
# ==============================
class KandyShopSimulation:
    def __init__(self, env, counters):
        self.env = env
        self.counters = simpy.Resource(env, capacity=counters)
        self.waiting_times = []
        self.queue_lengths = []
        self.queue_times = []
        self.total_busy_time = 0.0
        self.customers_served = 0

    def customer(self, arrival_min, service_time):
        yield self.env.timeout(arrival_min)
        arrive_time = self.env.now
        self.queue_lengths.append(len(self.counters.queue))
        self.queue_times.append(self.env.now)
        with self.counters.request() as req:
            yield req
            wait = self.env.now - arrive_time
            self.waiting_times.append(wait)
            yield self.env.timeout(service_time)
            self.total_busy_time += service_time
            self.customers_served += 1

# ==============================
# Run Simulation PER DAY
# ==============================
results = []
all_waiting_times = []
all_queue_lengths = []
all_queue_times = []  

for date, group in df.groupby('Date'):
    group = group.sort_values('DateTime').reset_index(drop=True)
    
    # Normalize time to minutes from first arrival of the day
    first_arrival = group['DateTime'].min()
    group['arrival_min'] = (group['DateTime'] - first_arrival).dt.total_seconds() / 60
    
    env = simpy.Environment()
    sim = KandyShopSimulation(env, NUM_COUNTERS)
    
    for _, row in group.iterrows():
        env.process(sim.customer(row['arrival_min'], row['ServiceMin']))
    
    # All customers to finish
    last_arrival = group['arrival_min'].max()
    max_service = group['ServiceMin'].max()
    simulation_end = last_arrival + max_service + 30  
    
    env.run(until=simulation_end)
    
    if sim.customers_served == 0:
        continue
    
    avg_wait = statistics.mean(sim.waiting_times)
    max_wait = max(sim.waiting_times) if sim.waiting_times else 0
    peak_queue = max(sim.queue_lengths) if sim.queue_lengths else 0
    utilization = (sim.total_busy_time / (simulation_end * NUM_COUNTERS)) * 100
    
    results.append({
        'Date': date.strftime('%m/%d/%Y'),
        'Customers': sim.customers_served,
        'Avg Wait (min)': round(avg_wait, 2),
        'Max Wait (min)': round(max_wait, 2),
        'Peak Queue': peak_queue,
        'Utilization (%)': round(utilization, 2)
    })
    
    # Collect for overall / plots
    all_waiting_times.extend(sim.waiting_times)
    all_queue_lengths.extend(sim.queue_lengths)
    all_queue_times.extend(sim.queue_times)
    
    print(f"\n--- {date.strftime('%m/%d/%Y')} ---")
    print(f"Customers served: {sim.customers_served}")
    print(f"Avg waiting time: {avg_wait:.2f} min")
    print(f"Max waiting time: {max_wait:.2f} min")
    print(f"Peak queue length: {peak_queue}")
    print(f"Utilization: {utilization:.2f}%")

# ==============================
# Summary Outputs
# ==============================
if results:
    summary_df = pd.DataFrame(results)
    print("\n=== DAILY SUMMARY TABLE ===")
    print(summary_df.to_string(index=False))
    
    overall_avg_wait = statistics.mean(all_waiting_times)
    overall_max_wait = max(all_waiting_times)
    overall_peak_queue = max(all_queue_lengths)
    avg_utilization = summary_df['Utilization (%)'].mean()
    
    print("\n=== OVERALL SUMMARY (Across All 4 Peak-Hour Periods) ===")
    print(f"Total customers: {len(all_waiting_times)}")
    print(f"Overall average waiting time: {overall_avg_wait:.2f} min")
    print(f"Overall maximum waiting time: {overall_max_wait:.2f} min")
    print(f"Overall peak queue length: {overall_peak_queue}")
    print(f"Average counter utilization during peak hours: {avg_utilization:.2f}%")

# ==============================
# Visualizations
# ==============================
# 1. Queue Length Over Time (all days overlaid)
plt.figure(figsize=(10,6))
plt.plot(all_queue_times, all_queue_lengths, alpha=0.7)
plt.xlabel("Time since first arrival of the day (minutes)")
plt.ylabel("Queue Length (waiting customers)")
plt.title("Queue Length Over Time - All Days")
plt.grid(alpha=0.3)
plt.show()

# 2. Overall Waiting Time Distribution
plt.figure(figsize=(8,5))
plt.hist(all_waiting_times, bins=20, edgecolor="black")
plt.xlabel("Waiting Time (minutes)")
plt.ylabel("Number of Customers")
plt.title("Overall Waiting Time Distribution")
plt.grid(alpha=0.3)
plt.show()

# 3. Waiting Time vs Arrival Time
plt.figure(figsize=(10,6))
plt.scatter(all_queue_times, all_waiting_times, alpha=0.6)
plt.xlabel("Arrival Time since start of day (minutes)")
plt.ylabel("Waiting Time (minutes)")
plt.title("Waiting Time vs Arrival Time - All Days")
plt.grid(alpha=0.3)
plt.show()
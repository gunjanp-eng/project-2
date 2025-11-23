import gzip
import random
import numpy as np
import matplotlib.pyplot as plt
from collections import Counter

# ----------------- Load reference histogram -----------------
ref_hist = {}
with open("reference.hist") as f:
    for line in f:
        L, freq = line.strip().split()
        ref_hist[int(L)] = float(freq)

max_len = max(ref_hist.keys())
ref_arr = np.zeros(max_len + 1)
for L, f in ref_hist.items():
    ref_arr[L] = f

# ----------------- Count query lengths -----------------
query_lengths = []

with gzip.open("query.bed.gz", "rt") as f:
    for line in f:
        chrom, start, end = line.split()[:3]
        L = int(end) - int(start)
        if L <= max_len:
            query_lengths.append(L)

query_lengths = np.array(query_lengths)

unique, counts = np.unique(query_lengths, return_counts=True)
query_count = np.zeros(max_len + 1)
query_count[unique] = counts

query_freq = query_count / query_count.sum()

# ----------------- Compute sampling probabilities -----------------
prob = np.zeros(max_len + 1)
nonzero = query_freq > 0
prob[nonzero] = np.minimum(1.0, ref_arr[nonzero] / query_freq[nonzero])

# ----------------- Perform sampling -----------------
sampled_lengths = []

with gzip.open("query.bed.gz", "rt") as f:
    for line in f:
        chrom, start, end = line.split()[:3]
        L = int(end) - int(start)
        if L <= max_len and random.random() < prob[L]:
            sampled_lengths.append(L)

sampled_lengths = np.array(sampled_lengths)

# ----------------- Build histograms for plotting -----------------
bins = np.arange(0, max_len + 1)

hist_query = np.bincount(query_lengths, minlength=max_len + 1)
hist_sampled = np.bincount(sampled_lengths, minlength=max_len + 1)
hist_query = hist_query / hist_query.sum()
hist_sampled = hist_sampled / hist_sampled.sum()

# ----------------- Plot -----------------
plt.figure(figsize=(12, 5), dpi=120)

plt.plot(bins, hist_query, color="purple", label=f"Query (n = {len(query_lengths):,})")
plt.plot(bins, ref_arr, color="green", label="Reference")
plt.plot(bins, hist_sampled, color="cyan", label=f"Rescaled (n = {len(sampled_lengths):,})")

plt.xlabel("Fragment Length")
plt.ylabel("Normalized Frequency")
plt.legend()
plt.tight_layout()
plt.show()

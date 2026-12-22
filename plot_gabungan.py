import matplotlib.pyplot as plt
import numpy as np

labels = [
    "Bulk Load (s)",
    "Read p95 (ms)",
    "Read p99 (ms)",
    "Filter Avg (ms)",
    "Update Avg (ms)",
    "Vector Avg (ms)",
]

cassandra_mean = [2675.734, 16.868, 20.970, 15.678, 20.354, 17.424]
cassandra_std = [2524.552, 0.472, 3.933, 0.203, 8.158, 1.689]

redis_mean = [304.1109, 2.5583, 3.8147, 6.5664, 7.1654, 3.3175]
redis_std = [9.4656, 0.4691, 0.8965, 1.1243, 0.6848, 0.6197]

fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
x = np.arange(len(labels[1:]))
w = 0.36

# Panel 1: Latensi (ms)
axes[0].bar(
    x - w / 2,
    cassandra_mean[1:],
    w,
    yerr=cassandra_std[1:],
    capsize=4,
    color="#1f77b4",
    label="Cassandra",
)
axes[0].bar(
    x + w / 2,
    redis_mean[1:],
    w,
    yerr=redis_std[1:],
    capsize=4,
    color="#ff7f0e",
    label="Redis",
)
axes[0].set_xticks(x)
axes[0].set_xticklabels(labels[1:], rotation=20, ha="right")
axes[0].set_ylabel("Latensi (ms)")
axes[0].set_title("Perbandingan Latensi (mean ± SD)")
axes[0].legend()
axes[0].grid(axis="y", linestyle="--", alpha=0.4)

# Panel 2: Waktu Bulk Load (s)
axes[1].bar(
    [0],
    [cassandra_mean[0]],
    yerr=[cassandra_std[0]],
    capsize=5,
    color="#1f77b4",
    label="Cassandra",
)
axes[1].bar(
    [1],
    [redis_mean[0]],
    yerr=[redis_std[0]],
    capsize=5,
    color="#ff7f0e",
    label="Redis",
)
axes[1].set_xticks([0, 1])
axes[1].set_xticklabels(["Cassandra", "Redis"])
axes[1].set_ylabel("Waktu (detik)")
axes[1].set_title("Perbandingan Waktu Bulk Load (mean ± SD)")
axes[1].legend()
axes[1].grid(axis="y", linestyle="--", alpha=0.4)

plt.tight_layout()
plt.savefig("grafik_gabungan_4_12.png", dpi=200)
print("DONE")
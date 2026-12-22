import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

def main():
    df_redis = pd.read_csv("hasil_redis.csv")
    df_cass = pd.read_csv("hasil_cassandra.csv")

    # 1. GRAFIK PERBANDINGAN LATENSI (AVG & P95)
    metrics = [
        ("Point Read\n(10k ops)", "read_avg_ms", "read_p95_ms"),
        ("Filtered Query\n(1k ops)", "filter_avg_ms", "filter_p95_ms"),
        ("Update\n(10k ops)", "update_avg_ms", "update_p95_ms"),
        ("Vector Search\n(Top-10 ANN)", "vector_avg_ms", "vector_p95_ms"),
    ]

    labels = [m[0] for m in metrics]
    redis_avg = [df_redis[m[1]].mean() for m in metrics]
    cass_avg = [df_cass[m[1]].mean() for m in metrics]
    redis_p95 = [df_redis[m[2]].mean() for m in metrics]
    cass_p95 = [df_cass[m[2]].mean() for m in metrics]

    x = np.arange(len(labels))
    width = 0.35

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), dpi=300)

    # Panel Kiri: Rata-rata Latensi
    rects1 = axes[0].bar(x - width/2, redis_avg, width, label="Redis Stack (In-Memory)", color="#EC407A")
    rects2 = axes[0].bar(x + width/2, cass_avg, width, label="Apache Cassandra 5.0 (Disk/LSM)", color="#5C6BC0")
    axes[0].set_title("Perbandingan Latensi Rata-Rata (ms) - Lebih Rendah Lebih Baik", fontsize=11, fontweight="bold")
    axes[0].set_ylabel("Latensi (ms)")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels)
    axes[0].grid(axis="y", linestyle="--", alpha=0.4)
    axes[0].legend()
    axes[0].bar_label(rects1, fmt="%.2f", padding=3, fontsize=8)
    axes[0].bar_label(rects2, fmt="%.2f", padding=3, fontsize=8)

    # Panel Kanan: Tail Latency (p95)
    rects3 = axes[1].bar(x - width/2, redis_p95, width, label="Redis p95 (ms)", color="#F48FB1")
    rects4 = axes[1].bar(x + width/2, cass_p95, width, label="Cassandra p95 (ms)", color="#9FA8DA")
    axes[1].set_title("Perbandingan Tail Latency Persentil ke-95 / p95 (ms)", fontsize=11, fontweight="bold")
    axes[1].set_ylabel("Latensi p95 (ms)")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels)
    axes[1].grid(axis="y", linestyle="--", alpha=0.4)
    axes[1].legend()
    axes[1].bar_label(rects3, fmt="%.2f", padding=3, fontsize=8)
    axes[1].bar_label(rects4, fmt="%.2f", padding=3, fontsize=8)

    plt.tight_layout()
    plt.savefig("grafik_latensi_perbandingan.png")
    plt.close()

    # 2. GRAFIK THROUGHPUT BULK INSERT
    fig, ax = plt.subplots(figsize=(7, 4.5), dpi=300)
    db_names = ["Redis Stack\n(HNSW Index)", "Apache Cassandra 5.0\n(SAI JVector Index)"]
    throughputs = [df_redis["insert_ops_sec"].mean(), df_cass["insert_ops_sec"].mean()]
    stds = [df_redis["insert_ops_sec"].std(), df_cass["insert_ops_sec"].std()]

    bars = ax.bar(db_names, throughputs, yerr=stds, capsize=6, width=0.45, color=["#EC407A", "#5C6BC0"])
    ax.set_title("Perbandingan Throughput Bulk Insert 100k Data + Indexing (ops/detik)", fontsize=11, fontweight="bold")
    ax.set_ylabel("Throughput (operasi / detik)")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.bar_label(bars, fmt="%.2f", padding=5, fontsize=9)

    plt.tight_layout()
    plt.savefig("grafik_throughput_insert.png")
    plt.close()
    print("Grafik berhasil dibuat: grafik_latensi_perbandingan.png & grafik_throughput_insert.png")

if __name__ == "__main__":
    main()
import json
import time
import random
import numpy as np
import pandas as pd
from cassandra.cluster import Cluster
from cassandra.concurrent import execute_concurrent_with_args

RUNS = 3
N_POINT_READS = 10_000
N_FILTER_QUERIES = 1_000
N_UPDATES = 10_000
N_VECTOR_SEARCH = 200

def load_dataset():
    records = []
    with open("dataset_ai_100k.jsonl", "r", encoding="utf-8") as f:
        for line in f:
            records.append(json.loads(line))
    with open("query_vectors.json", "r", encoding="utf-8") as f:
        queries = json.load(f)
    return records, queries

def calc_latency_stats(latencies_ms):
    arr = np.array(latencies_ms)
    return {
        "avg_ms": float(np.mean(arr)),
        "p95_ms": float(np.percentile(arr, 95)),
        "p99_ms": float(np.percentile(arr, 99)),
    }

def wait_for_indexes(session, sample_vec):
    """Tunggu hingga indeks SAI category & vector selesai dibangun sepenuhnya."""
    test_cat = session.prepare("SELECT doc_id FROM docs WHERE category = 'akademik' LIMIT 1")
    test_vec = session.prepare("SELECT doc_id FROM docs ORDER BY embedding ANN OF ? LIMIT 1")
    while True:
        try:
            list(session.execute(test_cat))
            list(session.execute(test_vec, [sample_vec]))
            break
        except Exception:
            time.sleep(2)

def run_single_benchmark(session, records, query_vectors, run_id):
    print(f"\n--- [CASSANDRA] Memulai Run ke-{run_id} ---")
    session.execute("DROP KEYSPACE IF EXISTS bench_ai;")
    time.sleep(2)
    session.execute("""
        CREATE KEYSPACE bench_ai
        WITH replication = {'class': 'SimpleStrategy', 'replication_factor': 1};
    """)
    session.set_keyspace("bench_ai")

    session.execute("""
        CREATE TABLE docs (
            doc_id text PRIMARY KEY,
            category text,
            created_at bigint,
            content text,
            embedding vector<float, 384>
        );
    """)

    # 1. BULK INSERT (100.000 records bertahap agar Memtable & RAM stabil)
    insert_stmt = session.prepare("""
        INSERT INTO docs (doc_id, category, created_at, content, embedding)
        VALUES (?, ?, ?, ?, ?)
    """)
    params = [
        (rec["doc_id"], rec["category"], rec["created_at"], rec["content"], rec["embedding"])
        for rec in records
    ]

    t0 = time.perf_counter()
    chunk_size = 5000
    for start in range(0, len(params), chunk_size):
        execute_concurrent_with_args(
            session,
            insert_stmt,
            params[start:start + chunk_size],
            concurrency=2
        )

    # Bangun Index SAI setelah data masuk dan tunggu hingga siap 100%
    session.execute("CREATE INDEX idx_category ON docs(category) USING 'sai';")
    session.execute("""
        CREATE INDEX idx_embedding ON docs(embedding) USING 'sai'
        WITH OPTIONS = {'similarity_function': 'COSINE'};
    """)
    wait_for_indexes(session, query_vectors[0])
    t_insert = time.perf_counter() - t0
    insert_throughput = len(records) / t_insert

    # 2. POINT READ (10.000 Read by Primary Key)
    random.seed(100 + run_id)
    read_stmt = session.prepare("SELECT doc_id, category, created_at, content FROM docs WHERE doc_id = ?")
    sample_ids = [f"doc_{random.randint(0, len(records)-1):06d}" for _ in range(N_POINT_READS)]
    read_latencies = []
    for did in sample_ids:
        ts = time.perf_counter()
        _ = list(session.execute(read_stmt, [did]))
        read_latencies.append((time.perf_counter() - ts) * 1000)
    read_stats = calc_latency_stats(read_latencies)

    # 3. FILTERED QUERY (1.000 query filter berdasarkan category)
    categories = ["akademik", "keuangan", "teknologi", "kesehatan", "umum"]
    filter_stmt = session.prepare("SELECT doc_id, category, content FROM docs WHERE category = ? LIMIT 20")
    filter_latencies = []
    for i in range(N_FILTER_QUERIES):
        cat = categories[i % len(categories)]
        ts = time.perf_counter()
        _ = list(session.execute(filter_stmt, [cat]))
        filter_latencies.append((time.perf_counter() - ts) * 1000)
    filter_stats = calc_latency_stats(filter_latencies)

    # 4. UPDATE (10.000 operasi update metadata category)
    update_stmt = session.prepare("UPDATE docs SET category = 'updated_ai' WHERE doc_id = ?")
    update_ids = [f"doc_{random.randint(0, len(records)-1):06d}" for _ in range(N_UPDATES)]
    update_latencies = []
    for did in update_ids:
        ts = time.perf_counter()
        session.execute(update_stmt, [did])
        update_latencies.append((time.perf_counter() - ts) * 1000)
    update_stats = calc_latency_stats(update_latencies)

    # 5. VECTOR SIMILARITY SEARCH (Top-10 ANN Cosine)
    vec_stmt = session.prepare("""
        SELECT doc_id, similarity_cosine(embedding, ?) AS score
        FROM docs
        ORDER BY embedding ANN OF ?
        LIMIT 10
    """)
    vec_latencies = []
    for i in range(N_VECTOR_SEARCH):
        q_vec = query_vectors[i % len(query_vectors)]
        ts = time.perf_counter()
        _ = list(session.execute(vec_stmt, [q_vec, q_vec]))
        vec_latencies.append((time.perf_counter() - ts) * 1000)
    vec_stats = calc_latency_stats(vec_latencies)

    result = {
        "run": run_id,
        "insert_time_s": round(t_insert, 4),
        "insert_ops_sec": round(insert_throughput, 2),
        "read_avg_ms": round(read_stats["avg_ms"], 4),
        "read_p95_ms": round(read_stats["p95_ms"], 4),
        "read_p99_ms": round(read_stats["p99_ms"], 4),
        "filter_avg_ms": round(filter_stats["avg_ms"], 4),
        "filter_p95_ms": round(filter_stats["p95_ms"], 4),
        "filter_p99_ms": round(filter_stats["p99_ms"], 4),
        "update_avg_ms": round(update_stats["avg_ms"], 4),
        "update_p95_ms": round(update_stats["p95_ms"], 4),
        "update_p99_ms": round(update_stats["p99_ms"], 4),
        "vector_avg_ms": round(vec_stats["avg_ms"], 4),
        "vector_p95_ms": round(vec_stats["p95_ms"], 4),
        "vector_p99_ms": round(vec_stats["p99_ms"], 4),
    }
    print(result)
    return result

def main():
    cluster = Cluster(["127.0.0.1"], port=9042)
    session = cluster.connect()
    session.default_timeout = 60
    session.default_timeout = 60.0
    records, query_vectors = load_dataset()

    all_runs = []
    for run_id in range(1, RUNS + 1):
        res = run_single_benchmark(session, records, query_vectors, run_id)
        all_runs.append(res)

    df = pd.DataFrame(all_runs)
    df.to_csv("hasil_cassandra.csv", index=False)

    print("\n=== RANGKUMAN CASSANDRA (RATA-RATA ± STD DEV) ===")
    for col in df.columns:
        if col == "run":
            continue
        mean_val = df[col].mean()
        std_val = df[col].std()
        print(f"{col:18s}: {mean_val:.4f} ± {std_val:.4f}")

    cluster.shutdown()

if __name__ == "__main__":
    main()
import json
import time
import random
import statistics
import numpy as np
import pandas as pd
import redis
from redis.commands.search.field import TextField, TagField, NumericField, VectorField
from redis.commands.search.index_definition import IndexDefinition, IndexType
from redis.commands.search.query import Query

RUNS = 3
BATCH_SIZE = 2000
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

def run_single_benchmark(r, records, query_vectors, run_id):
    print(f"\n--- [REDIS] Memulai Run ke-{run_id} ---")
    r.flushall()

    # Buat Index RediSearch (untuk Filtered Query & Vector Search)
    schema = (
        TagField("category"),
        NumericField("created_at"),
        TextField("content"),
        VectorField(
            "embedding",
            "HNSW",
            {"TYPE": "FLOAT32", "DIM": 384, "DISTANCE_METRIC": "COSINE"}
        ),
    )
    r.ft("idx:docs").create_index(
        schema,
        definition=IndexDefinition(prefix=["doc:"], index_type=IndexType.HASH)
    )

    # 1. BULK INSERT (100.000 records menggunakan Pipeline)
    t0 = time.perf_counter()
    pipe = r.pipeline(transaction=False)
    for idx, rec in enumerate(records):
        vec_bytes = np.array(rec["embedding"], dtype=np.float32).tobytes()
        pipe.hset(
            f"doc:{rec['doc_id']}",
            mapping={
                "category": rec["category"],
                "created_at": rec["created_at"],
                "content": rec["content"],
                "embedding": vec_bytes,
            }
        )
        if (idx + 1) % BATCH_SIZE == 0:
            pipe.execute()
    pipe.execute()
    t_insert = time.perf_counter() - t0
    insert_throughput = len(records) / t_insert

    # Tunggu indexing background selesai
    time.sleep(2)

    # 2. POINT READ (10.000 Read by Key)
    random.seed(100 + run_id)
    sample_ids = [f"doc:doc_{random.randint(0, len(records)-1):06d}" for _ in range(N_POINT_READS)]
    read_latencies = []
    for key in sample_ids:
        ts = time.perf_counter()
        _ = r.hgetall(key)
        read_latencies.append((time.perf_counter() - ts) * 1000)
    read_stats = calc_latency_stats(read_latencies)

    # 3. FILTERED QUERY (1.000 query filter berdasarkan category)
    categories = ["akademik", "keuangan", "teknologi", "kesehatan", "umum"]
    filter_latencies = []
    for i in range(N_FILTER_QUERIES):
        cat = categories[i % len(categories)]
        q = Query(f"@category:{{{cat}}}").paging(0, 20).return_fields("category", "content")
        ts = time.perf_counter()
        _ = r.ft("idx:docs").search(q)
        filter_latencies.append((time.perf_counter() - ts) * 1000)
    filter_stats = calc_latency_stats(filter_latencies)

    # 4. UPDATE (10.000 operasi update metadata category)
    update_ids = [f"doc:doc_{random.randint(0, len(records)-1):06d}" for _ in range(N_UPDATES)]
    update_latencies = []
    for key in update_ids:
        ts = time.perf_counter()
        r.hset(key, "category", "updated_ai")
        update_latencies.append((time.perf_counter() - ts) * 1000)
    update_stats = calc_latency_stats(update_latencies)

    # 5. VECTOR SIMILARITY SEARCH (Top-10 Cosine Similarity)
    vec_latencies = []
    for i in range(N_VECTOR_SEARCH):
        q_vec = np.array(query_vectors[i % len(query_vectors)], dtype=np.float32).tobytes()
        q = (
            Query("*=>[KNN 10 @embedding $vec AS score]")
            .sort_by("score")
            .return_fields("score")
            .paging(0, 10)
            .dialect(2)
        )
        ts = time.perf_counter()
        _ = r.ft("idx:docs").search(q, query_params={"vec": q_vec})
        vec_latencies.append((time.perf_counter() - ts) * 1000)
    vec_stats = calc_latency_stats(vec_latencies)

    mem_info = r.info("memory")
    used_mem_mb = mem_info["used_memory"] / (1024 * 1024)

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
        "memory_mb": round(used_mem_mb, 2),
    }
    print(result)
    return result

def main():
    r = redis.Redis(host="localhost", port=6379, decode_responses=False)
    records, query_vectors = load_dataset()

    all_runs = []
    for run_id in range(1, RUNS + 1):
        res = run_single_benchmark(r, records, query_vectors, run_id)
        all_runs.append(res)

    df = pd.DataFrame(all_runs)
    df.to_csv("hasil_redis.csv", index=False)

    print("\n=== RANGKUMAN REDIS (RATA-RATA ± STD DEV) ===")
    for col in df.columns:
        if col == "run":
            continue
        mean_val = df[col].mean()
        std_val = df[col].std()
        print(f"{col:18s}: {mean_val:.4f} ± {std_val:.4f}")

if __name__ == "__main__":
    main()
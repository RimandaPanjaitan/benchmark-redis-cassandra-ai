import json
import numpy as np
from cassandra.cluster import Cluster

# 1. Load dataset & query
with open("dataset_ai_100k.jsonl", "r", encoding="utf-8") as f:
    records = [json.loads(line) for line in f]
with open("query_vectors.json", "r", encoding="utf-8") as f:
    queries = json.load(f)

ids = [r["id"] for r in records]
# Sesuaikan nama key vektor jika berbeda (mis. "vector" atau "embedding")
vecs = np.array([r.get("vector") or r.get("embedding") for r in records], dtype=np.float32)
vecs_norm = vecs / (np.linalg.norm(vecs, axis=1, keepdims=True) + 1e-10)

# 2. Koneksi ke Cassandra (pastikan kontainer & tabel bench_ai.docs masih ada)
cluster = Cluster(["127.0.0.1"])
session = cluster.connect("bench_ai")
stmt = session.prepare("SELECT id FROM docs ORDER BY embedding ANN OF ? LIMIT 10")

recalls = []
for q in queries[:200]:
    q_vec = np.array(q, dtype=np.float32)
    q_norm = q_vec / (np.linalg.norm(q_vec) + 1e-10)
    # Ground truth brute-force cosine similarity
    sims = vecs_norm @ q_norm
    top10_exact = set(ids[i] for i in np.argsort(sims)[-10:])
    
    # Hasil ANN Cassandra
    rows = session.execute(stmt, [q_vec.tolist()])
    top10_ann = set(r.id for r in rows)
    
    recall = len(top10_exact & top10_ann) / 10.0
    recalls.append(recall)

print(f"Rata-rata Recall@10 Cassandra (200 query): {np.mean(recalls):.4f}")
cluster.shutdown()
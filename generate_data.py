import json
import random
import time
import numpy as np

NUM_RECORDS = 100_000
EMBEDDING_DIM = 384
CATEGORIES = ["akademik", "keuangan", "teknologi", "kesehatan", "umum"]

TOPICS = [
    "Sistem manajemen basis data terdistribusi untuk pemrosesan big data skala besar.",
    "Arsitektur Retrieval-Augmented Generation menggunakan pencarian vektor semantik.",
    "Optimasi latensi rendah pada online feature store untuk inferensi model machine learning.",
    "Analisis perbandingan konsistensi tunable pada sistem penyimpanan berbasis LSM-tree.",
    "Penerapan memori jangka pendek dan caching semantik pada agen kecerdasan buatan."
]

def main():
    print(f"Generating {NUM_RECORDS:,} AI dataset records (dim={EMBEDDING_DIM})...")
    start = time.time()
    np.random.seed(42)
    random.seed(42)

    # Generate normalized float32 embeddings (100.000 x 384)
    embeddings = np.random.randn(NUM_RECORDS, EMBEDDING_DIM).astype(np.float32)
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    embeddings = embeddings / norms

    base_ts = 1734300000
    records = []
    for i in range(NUM_RECORDS):
        cat = CATEGORIES[i % len(CATEGORIES)]
        topic = TOPICS[i % len(TOPICS)]
        records.append({
            "doc_id": f"doc_{i:06d}",
            "category": cat,
            "created_at": base_ts + i,
            "content": f"[Record #{i}] {topic} Kategori layanan: {cat}.",
            "embedding": embeddings[i].tolist()
        })

    # Simpan dataset utama dalam format JSONL agar hemat memori saat dibaca
    with open("dataset_ai_100k.jsonl", "w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec) + "\n")

    # Simpan 100 query vektor terpisah untuk uji Vector Similarity Search
    query_vectors = embeddings[:100].tolist()
    with open("query_vectors.json", "w", encoding="utf-8") as f:
        json.dump(query_vectors, f)

    elapsed = time.time() - start
    print(f"Selesai dalam {elapsed:.2f} detik!")
    print("File tersimpan: dataset_ai_100k.jsonl dan query_vectors.json")

if __name__ == "__main__":
    main()
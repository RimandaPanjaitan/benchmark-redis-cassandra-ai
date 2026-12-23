import json, re, numpy as np, redis
from redis.commands.search.query import Query

DATASET, QUERIES = "dataset_ai_100k.jsonl", "query_vectors.json"
INDEX, VEC_FIELD, K = "idx:docs", "embedding", 10
num = lambda s: int(re.findall(r"\d+", str(s))[-1])

ids, vecs = [], []
with open(DATASET, encoding="utf-8") as f:
    for line in f:
        r = json.loads(line)
        ids.append(num(r["doc_id"]))
        vecs.append(r["embedding"])

ids = np.array(ids)
X = np.array(vecs, dtype=np.float32)
X /= np.linalg.norm(X, axis=1, keepdims=True)
Q = np.array(json.load(open(QUERIES)), dtype=np.float32)[:200]
Q /= np.linalg.norm(Q, axis=1, keepdims=True)

truth = [set(ids[np.argsort(-(X @ q))[:K]]) for q in Q]
r = redis.Redis(host="127.0.0.1", port=6379)

for ef in (10, 50, 100, 200):
    rec = []
    for q, t in zip(Q, truth):
        qu = (Query(f"*=>[KNN {K} @{VEC_FIELD} $vec EF_RUNTIME $ef AS score]")
              .sort_by("score").return_fields("score").paging(0, K).dialect(2))
        res = r.ft(INDEX).search(qu, query_params={"vec": q.tobytes(), "ef": ef})
        rec.append(len({num(d.id) for d in res.docs} & t) / K)
    print(f"EF_RUNTIME={ef}: Recall@10 = {np.mean(rec):.4f}")
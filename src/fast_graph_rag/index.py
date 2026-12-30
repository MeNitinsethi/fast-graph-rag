"""Inverted index + graph neighbour expansion, benchmarked vs naive scan."""
import re, time, random
from collections import defaultdict, Counter
STOP=set("the a an and or of to in is are for on with as by at from".split())
def tokenise(text): return [t for t in re.findall(r"[a-z0-9]+",text.lower()) if t not in STOP and not t.isdigit()]

class FastGraphRAG:
    def __init__(self,docs,links=None):
        """docs: list of dicts with id, text, entities(optional). links: {id:{ids}}."""
        self.docs={d["id"]:d for d in docs}
        self.index=defaultdict(set)          # term -> doc ids (posting lists)
        self.tf={}
        for d in docs:
            counts=Counter(tokenise(d["text"])); self.tf[d["id"]]=counts
            for term in counts: self.index[term].add(d["id"])
        self.graph=defaultdict(set)
        if links:
            for a,bs in links.items():
                for b in bs: self.graph[a].add(b); self.graph[b].add(a)
        else:  # derive links from shared entities
            by_ent=defaultdict(list)
            for d in docs:
                for e in d.get("entities",[]): by_ent[e].append(d["id"])
            for ids in by_ent.values():
                for a in ids:
                    for b in ids:
                        if a!=b: self.graph[a].add(b)
    def search(self,query,k=5,expand=True):
        terms=tokenise(query); scores=Counter()
        for t in terms:                       # only docs in posting lists are touched
            for doc_id in self.index.get(t,()):
                scores[doc_id]+=self.tf[doc_id][t]
        ranked=sorted(scores.items(),key=lambda x:-x[1])
        if expand and ranked:
            extra=Counter()
            for doc_id,score in ranked[:k]:
                for nb in self.graph.get(doc_id,()):
                    if nb not in scores: extra[nb]+=0.5*score  # discounted neighbour
            ranked=sorted(list(scores.items())+list(extra.items()),key=lambda x:-x[1])
        return [{"id":i,"score":round(s,2),"text":self.docs[i]["text"]} for i,s in ranked[:k]]
    def naive_search(self,query,k=5):
        """Baseline: tokenise and score every document, every query."""
        terms=tokenise(query); scores=[]
        for doc_id,d in self.docs.items():
            counts=Counter(tokenise(d["text"]))
            s=sum(counts[t] for t in terms)
            if s: scores.append((doc_id,s))
        scores.sort(key=lambda x:-x[1])
        return [{"id":i,"score":s,"text":self.docs[i]["text"]} for i,s in scores[:k]]

TOPICS=[("vector search embeddings retrieval index",["VectorDB","Embedding"]),
        ("graph database nodes edges traversal",["GraphDB","Traversal"]),
        ("salary payroll hr employees hiring",["HR","Payroll"]),
        ("forecast demand sales revenue pipeline",["Sales","Forecast"]),
        ("chatbot support tickets resolution",["Support","Chatbot"])]
def make_corpus(n=2000,seed=7):
    rng=random.Random(seed); docs=[]
    for i in range(n):
        words,ents=TOPICS[i%len(TOPICS)]
        filler=" ".join(rng.choice(words.split()) for _ in range(18))
        docs.append({"id":i,"text":f"Document {i} about {words}. {filler}.","entities":ents})
    return docs

def benchmark(n=2000,queries=None,repeats=20):
    queries=queries or ["vector embeddings retrieval","graph traversal nodes","sales forecast revenue"]
    rag=FastGraphRAG(make_corpus(n)); rows=[]
    for q in queries:
        t0=time.perf_counter()
        for _ in range(repeats): fast=rag.search(q,k=5,expand=False)
        t_fast=(time.perf_counter()-t0)/repeats*1000
        t0=time.perf_counter()
        for _ in range(repeats): slow=rag.naive_search(q,k=5)
        t_slow=(time.perf_counter()-t0)/repeats*1000
        overlap=len({r["id"] for r in fast}&{r["id"] for r in slow})
        rows.append({"query":q,"index_ms":round(t_fast,3),"naive_ms":round(t_slow,3),
                     "speedup":round(t_slow/max(t_fast,1e-9),1),"top5_overlap":overlap})
    return rows

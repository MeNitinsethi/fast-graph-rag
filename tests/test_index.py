import sys,os,unittest
sys.path.insert(0,os.path.join(os.path.dirname(__file__),"..","src"))
from fast_graph_rag.index import FastGraphRAG, make_corpus, benchmark, tokenise
DOCS=[{"id":1,"text":"vector search embeddings","entities":["VectorDB"]},
      {"id":2,"text":"vector index tuning","entities":["VectorDB"]},
      {"id":3,"text":"salary payroll hr","entities":["HR"]},
      {"id":4,"text":"annual leave policy","entities":["HR"]}]
class T(unittest.TestCase):
    def setUp(self): self.rag=FastGraphRAG(DOCS)
    def test_tokenise(self): self.assertEqual(tokenise("The Vector, Search!"),["vector","search"])
    def test_search_ranks_match(self): self.assertEqual(self.rag.search("vector embeddings",expand=False)[0]["id"],1)
    def test_posting_list(self): self.assertEqual(self.rag.index["vector"],{1,2})
    def test_expansion_adds_neighbour(self):
        ids=[r["id"] for r in self.rag.search("salary payroll",k=4,expand=True)]
        self.assertIn(4,ids)  # linked via HR entity, no keyword match
    def test_no_expansion_no_neighbour(self):
        ids=[r["id"] for r in self.rag.search("salary payroll",k=4,expand=False)]
        self.assertNotIn(4,ids)
    def test_naive_agrees_on_top(self):
        self.assertEqual(self.rag.naive_search("vector embeddings")[0]["id"],
                         self.rag.search("vector embeddings",expand=False)[0]["id"])
    def test_corpus_size(self): self.assertEqual(len(make_corpus(50)),50)
    def test_benchmark_shape(self):
        rows=benchmark(n=300,repeats=3); self.assertEqual(len(rows),3)
        for r in rows: self.assertGreater(r["speedup"],0); self.assertLessEqual(r["top5_overlap"],5)
if __name__=="__main__": unittest.main()

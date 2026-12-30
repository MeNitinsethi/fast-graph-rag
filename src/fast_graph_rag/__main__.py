from .index import FastGraphRAG, make_corpus, benchmark
def main():
    rag=FastGraphRAG(make_corpus(2000))
    print("Indexed 2000 docs,",len(rag.index),"terms")
    for r in rag.search("vector embeddings retrieval",k=5):
        print(f"  doc {r['id']} score {r['score']}: {r['text'][:80]}...")
    print("\nBenchmark (mean ms/query over repeats):")
    for row in benchmark(): print(" ",row)
if __name__=="__main__": main()

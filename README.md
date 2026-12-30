# Fast Graph RAG — An Inverted Index Plus Graph Neighbour Expansion

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MeNitinsethi/fast-graph-rag/blob/main/notebook.ipynb)

## The layman story
Searching a library by reading every book for every question is slow. A librarian instead keeps an index card for each word listing exactly which books contain it — that is an inverted index. This project builds that index, answers queries by looking up only the relevant documents, then expands through a small document graph (documents linked by shared entities) to also surface neighbours that use different words for the same topic. It then benchmarks itself against the naive read-everything scan so the speed claim is measured, not asserted.

## Why is this used?
Retrieval speed decides whether RAG feels instant or broken as a corpus grows. An inverted index turns query cost from 'scan every document' into 'visit only documents containing a query term', and graph neighbour expansion recovers related documents that pure keyword matching misses — speed and recall together.

## Where else can this be used?
- Internal search over wikis, tickets and manuals at growing scale.
- E-commerce / catalogue search with related-item expansion.
- News and research archives where entities link stories.
- Any RAG system whose corpus outgrows brute-force scanning.

## How Nitin can explain he worked on it
"I built a fast retrieval layer combining an inverted index with graph neighbour expansion, and I benchmarked it against a naive full scan on a generated 2,000-document corpus. The index answers from posting lists instead of scanning, expansion follows shared-entity links to recover related documents, and the benchmark reports real timings plus result overlap so the trade-off is honest."

## Architecture
```
Corpus -> Tokeniser -> Inverted index {term: {doc ids}} + entity graph {doc: {neighbour docs}}
Query  -> Posting-list lookup + term scoring -> top hits
       -> Neighbour expansion (discounted score) -> ranked results
Benchmark: same queries via naive scan vs index, timed with time.perf_counter
```
Key files: `src/fast_graph_rag/index.py` (index, expansion, naive baseline, benchmark), `src/fast_graph_rag/__main__.py` (demo).

## Run it (offline, no paid APIs)
```bash
pip install -r requirements.txt
PYTHONPATH=src python -m fast_graph_rag
PYTHONPATH=src python -m unittest discover -s tests -v
```
Open `notebook.ipynb` for the guided, explained walkthrough (summary and roadmap at the top, snippets importing `src/`, visualisation and numbers).

## Design choices and limits
- Original code written for this project; standard library + NumPy only, fully offline.
- Deterministic rule/template logic instead of a paid LLM, so every result is reproducible and testable. The interfaces are shaped so a real LLM or embedding model could be plugged in later behind the same functions.
- Sample data is small and synthetic on purpose: the point is the mechanism, proved by tests, not a claim about production scale.

## Inspiration credit
Inspired by the topic list in Instagram @jaggs.hq '30 AI Projects' (reference only). No third-party code was copied; all implementation here is original.

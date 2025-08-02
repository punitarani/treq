# TREQ - MCP Tool Ranking, Retrieval, and Efficient Querying

## Background and Problem Scope

MCP (Model Context Protocol) adoption is exploding: within six months of its late-2024 release, over **22,000** GitHub
repos referenced MCP, and companies like OpenAI, Google, and many dev tools have integrated it. This growth makes the
*M×N* integration problem acute: each new client can potentially access thousands of tools across hundreds of servers.
LLM context windows are growing, but naively including all tool descriptions in prompts leads to **prompt bloat** and
poor tool selection. Recent research (RAG-MCP) identifies this as a major bottleneck – with simple baselines only \~13%
accurate at picking the right tool, versus >43% with retrieval-augmented methods. Industry analysts note that
discovering and indexing MCP servers/tools is largely manual today; “integrating new servers is time-consuming, and AI
agents can’t dynamically discover or adapt to available servers”. In short, *the more MCP servers and tools emerge, the
worse the discovery problem becomes* – effectively a “PageRank” problem of finding the best tools for a task.

## Existing and Related Work

Several recent projects tackle **tool retrieval and ranking** for LLMs, though few focus exactly on MCP-style graphs of
servers/tools:

* **RAG-MCP (ArXiv 2025)** – Proposes a RAG pipeline specifically for MCP: tools are indexed externally (e.g. vector
  DB), so the LLM only sees a filtered subset. This cuts prompt size >50% and triples tool-selection accuracy (to \~43%)
  by doing *semantic search* on tool descriptions first. RAG-MCP shows direct benefit of offloading tool discovery.
* **MCP Aggregator (Open-Source Server)** – A community server (“Aggregator”) scrapes metadata from many MCP servers and
  embeds them into a vector DB (e.g. Pinecone). It provides APIs so an LLM can query for matching tools across *all*
  servers. This solves cross-server discovery via semantic search: “aggregates tools from multiple MCP servers into a
  vector database, enabling LLMs to efficiently search and utilize a collective set of capabilities”.
* **Graph-RAG Approaches (Knowledge-Graph RAG)** – In adjacent RAG domains, *graph-based* retrieval is showing huge
  gains. For example, Microsoft’s **GraphRAG** constructs an LLM-generated knowledge graph from data and then traverses
  it for context. This yields 2–3× better answers than text-only RAG. Similarly, Elastic’s tutorial shows combining
  vector search with graph traversal and PageRank-style ranking to expand context. These techniques hint that building a
  **graph of tools/servers** and using link-analysis (e.g. Personalized PageRank) could improve tool ranking.
* **Tool Retrieval Research (Non-MCP)** – In general, tool-selection has been recognized as critical. For instance,
  *MassTool* (ArXiv 2025) introduces a search-based two-stage model with a graph-convolution network to match queries to
  tools, explicitly optimizing retrieval accuracy. *ToolGen* (ICLR 2025) takes another tack by embedding tools
  in-model (each tool as a special token), allowing an LLM to “call” \~47K tools natively (no external retrieval). These
  works underscore the growing need to handle thousands of tools.
* **Decentralized Registry Proposals** – The MCP community is already discussing tool/server indices. For example,
  “MCPBar” is a proposed decentralized index using `mcp.json` manifests (like npm’s `package.json`) so clients can
  discover servers in a federated way. Others advocate a distributed “Fediverse” model to avoid a single-index
  bottleneck. This suggests any MVP should support both *centralized* and *peer-to-peer* modes.

## Proposed MVP Architecture

To meet the requirements (lightweight, accurate, scalable, extendible, and deployable on edge or cloud), we propose a *
*hybrid semantic+graph retrieval framework**. Key components:

1. **Tool Metadata & Embeddings:** Each MCP *tool* (or server) is represented by metadata: name, description, tags, plus
   a semantic **embedding** (e.g. 384-dim vector from a Sentence-Transformers model). When new tools/servers are added,
   their metadata is indexed and embedded (this can be automated via the MCP “list\_tools” API). This index is *
   *incrementally updatable** (we can add/remove entries without rebuilding entire index).

2. **Vector Search Index:** We maintain a vector similarity search index using ChromaDB, which provides excellent
   performance with Python bindings, supports incremental updates, and is extremely fast and memory-efficient.
   ChromaDB handles the embedding storage and similarity search seamlessly. A query (text or intent embedding) is run
   against this index to fetch the top-K candidate tools/servers by semantic relevance. This handles broad matching in
   thousands of tools. Any similar vector database (HNSW, Annoy, Faiss, Pinecone, etc.) can be substituted.

3. **Graph Structure:** Concurrently, we construct a **directed graph** whose nodes are *tools* and *servers*. Edges
   link a server to each tool it hosts, and we can also link related tools (e.g. based on shared tags or co-occurrence).
   This graph can be stored simply (e.g. adjacency lists in a local DB or even memory) and is lightweight (tens of
   thousands of nodes is trivial for in-memory graph libraries).

4. **Ranking via PageRank / Scoring:** To incorporate global importance and connectivity, we run a graph-based ranking (
   e.g. Personalized PageRank) over this network. For example, seeding the PPR with the semantic-match nodes ensures
   that strongly connected tools “nearby” also get high rank. This mimics Graph-RAG’s idea of traversing relationships.
   Alternatively, a simpler PageRank on the entire graph (possibly weighted by edge metadata like usage or trust) gives
   an authority score to servers/tools. We then **merge scores**: e.g. combine the vector-similarity score with the
   PageRank-based score (and any other heuristic such as user-preferences or tool popularity) to produce a final ranking
   of relevant tools.

5. **Retrieval API:** The MVP exposes a simple API (or library call) for “Find best tool(s) for query Q”. On a query, it
   embeds Q (using the same encoder), retrieves top candidates via the vector index, optionally expands those via the
   graph (PPR or neighbor lookup), then returns the top-N tools ranked by combined score. The results include the tool’s
   server endpoint so the LLM agent can call it. This pipeline ensures we filter thousands down to a few best choices *
   *quickly and accurately** (as shown by RAG-MCP’s speedup and accuracy gains, and GraphRAG’s demonstrated
   improvements).

6. **Extendibility & Updates:** The system supports dynamic updates. When a new MCP server or tool appears (discovered
   via a registry or manually added), we index its metadata and insert its embedding into the vector index (ChromaDB
   allows fast incremental insert). We also add it as a node in the graph and link edges. Removing or updating tools is
   equally easy (update ChromaDB collection, update graph). No "down-time" rebuilds are needed.

7. **Lightweight Stack:** To keep it edge-friendly, we minimize heavy components. The core can be a Python service (e.g.
   FastAPI) or even a CLI utility. Required libraries: a small embedding model (e.g.
   `sentence-transformers/all-MiniLM-L6-v2`), ChromaDB for vector storage, and a graph library like NetworkX (or
   plugins for Neo4j, ArangoDB, etc. for larger scale deployments). NetworkX works excellently with \~10^4 nodes, while
   graph database plugins enable scaling to millions of nodes. We avoid heavy infrastructure: metadata and graph edges
   can live in lightweight storage. This whole stack can be containerized (Python + PyPI libs only). TypeScript clients
   (in Node or browser) can call this service or embed compatible vector search libraries.

8. **Distributed vs Central Deployment:**

    * *Centralized (Cloud)*: Run one global service that indexes all known MCP servers/tools. Clients (LLM agents) query
      it to find tools anywhere. This is easiest to scale (vector DB like Weaviate or Pinecone is optional) and ensure
      fresh updates. It can also act as the “MCP registry” layer.
    * *Distributed (Edge)*: For offline or privacy, each client could ship a slim index of only its subscribed servers
      or frequently used tools. The same vector/search/graph pipeline runs locally. Periodic sync with a central feed (
      pull new embeddings) keeps it fresh. This fits the “Fediverse-like” decentralized model discussed in MCP
      community. In either mode, the same API logic applies; only how and where the index lives differs.

By combining **semantic search** with a **graph ranking layer**, this MVP matches the proposal's needs: it's *
*lightweight** (minimal dependencies like ChromaDB and NetworkX), **scalable** to tens of thousands of entries
(ChromaDB handles >10^4 points easily, and graph libraries scale from NetworkX to Neo4j plugins), and **fast**
(vector queries are sub-10ms for our scale). It's also **accurate**—experimentation with Graph-RAG and RAG-MCP show
that adding graph structure and retrieval cuts hallucinations and picks better tools. Finally, it's **modular**: one
can swap the vector store (ChromaDB, Pinecone, Weaviate), graph backend (NetworkX to Neo4j), or ranking algorithm.

&##x20;*Figure: Example LLM-generated knowledge graph (from Microsoft’s GraphRAG). Our MCP-tool graph would be similar
in concept, linking tools and servers for rich context retrieval.*

## Implementation Stack and Tools

* **Embedding/Vector Search:** Use Python's *sentence-transformers* for converting queries/tools to vectors. Index with
  **ChromaDB** (fast, Python-native, incremental updates). (Alternatives: HNSW, Annoy, Faiss, Pinecone, Weaviate, or
  other vector databases as needed.)
* **Graph Management:** Use Python *NetworkX* for lightweight graph operations, with optional plugins for Neo4j,
  ArangoDB, or other graph databases for larger deployments. NetworkX handles <100k nodes efficiently, while graph
  database plugins enable scaling to millions of nodes with distributed PageRank/PPR algorithms.
* **Storage:** Keep tool metadata (names, embeddings, usage stats) in SQLite or JSON for simplicity. The vector index
  can be pickled to disk.
* **Server/Client:** Expose a small REST API (FastAPI in Python) or a CLI. The client (possibly a TypeScript/Node app)
  calls this API to get ranked tool lists. For a fully JS solution, one could use a JS HNSW implementation and DGraph,
  but Python has richer ML support.
* **Containerization:** Dockerize the service with only Python, PyPI packages (`chromadb`, `networkx`,
  `sentence-transformers`, etc.). This can run on IoT/edge (assuming CPU-backed inference).

Overall, this MVP leverages **open-source building blocks** and aligns with emerging efforts (vector-indexed tool
registries and graph-based RAG). By combining them thoughtfully, we create a *“PageRank for MCP tools”* that is light
enough for edge devices yet powerful enough to quickly surface the best tools for any LLM agent.

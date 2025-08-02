from mcp.types import Tool
from typing import List, Dict, Tuple

from treq.embed import embed_texts
from treq.utils import tensor_to_list, create_minimal_tool_input_schema
from treq.vector import VectorStore
from treq.graph import ToolGraph


class ToolQueryEngine:
    """Hybrid semantic + graph search engine for MCP tools."""

    def __init__(self, vector_store: VectorStore, tool_graph: ToolGraph):
        """Initialize with vector store and graph instances."""
        self.vector_store = vector_store
        self.tool_graph = tool_graph

        self.vector_weight = 0.7
        self.graph_weight = 0.3

    def search_tools(
        self,
        query: str,
        n_results: int = 10,
        use_personalized_pagerank: bool = True,
        vector_candidates: int = 20,
    ) -> List[Tool]:
        """Search for tools using hybrid semantic + graph approach.

        Args:
            query: Search query string
            n_results: Number of final results to return
            use_personalized_pagerank: Whether to use personalized PageRank
            vector_candidates: Number of vector candidates to consider

        Returns:
            List of Tool objects ranked by hybrid score
        """
        if not query.strip():
            return []

        query_embedding = self._embed_query(query)
        vector_results = self.vector_store.search_tools(
            query_embedding, n_results=vector_candidates
        )

        if not vector_results:
            return []

        candidate_tool_ids = [tool_id for tool_id, _, _ in vector_results]
        graph_scores = self.tool_graph.get_tool_scores(
            candidate_tool_ids, use_personalized=use_personalized_pagerank
        )

        hybrid_scores = self._compute_hybrid_scores(vector_results, graph_scores)

        sorted_tools = sorted(hybrid_scores.items(), key=lambda x: x[1], reverse=True)[
            :n_results
        ]

        return self._convert_to_tools(sorted_tools)

    def search_servers(self, query: str, n_results: int = 5) -> List[str]:
        """Search for servers using vector similarity.

        Args:
            query: Search query string
            n_results: Number of server names to return

        Returns:
            List of server names ranked by relevance
        """
        if not query.strip():
            return []

        query_embedding = self._embed_query(query)
        server_results = self.vector_store.search_servers(query_embedding, n_results)

        return [server_name for server_name, _ in server_results]

    def get_server_tools(self, server_name: str) -> List[Tool]:
        """Get all tools for a specific server.

        Args:
            server_name: Name of the server

        Returns:
            List of Tool objects for the server
        """
        tool_ids = self.vector_store.get_server_tools(server_name)

        tool_scores = [(tool_id, 1.0) for tool_id in tool_ids]

        return self._convert_to_tools(tool_scores)

    def _embed_query(self, query: str) -> List[float]:
        """Generate embedding for query text."""
        query_tensor = embed_texts([query])[0]
        return tensor_to_list(query_tensor)

    def _compute_hybrid_scores(
        self,
        vector_results: List[Tuple[str, str, float]],
        graph_scores: Dict[str, float],
    ) -> Dict[str, float]:
        """Compute hybrid scores combining vector similarity and PageRank.

        Args:
            vector_results: List of (tool_id, server_name, similarity_score)
            graph_scores: Dict of tool_id -> PageRank score

        Returns:
            Dict of tool_id -> hybrid_score
        """
        hybrid_scores = {}

        vector_scores = {tool_id: sim_score for tool_id, _, sim_score in vector_results}
        max_vector_score = max(vector_scores.values()) if vector_scores else 1.0
        min_vector_score = min(vector_scores.values()) if vector_scores else 0.0
        vector_range = max_vector_score - min_vector_score or 1.0

        if graph_scores:
            max_graph_score = max(graph_scores.values())
            min_graph_score = min(graph_scores.values())
            graph_range = max_graph_score - min_graph_score or 1.0
        else:
            max_graph_score = min_graph_score = graph_range = 1.0

        for tool_id, _, vector_score in vector_results:
            norm_vector_score = (vector_score - min_vector_score) / vector_range

            graph_score = graph_scores.get(tool_id, 0.0)
            norm_graph_score = (graph_score - min_graph_score) / graph_range

            hybrid_score = (
                self.vector_weight * norm_vector_score
                + self.graph_weight * norm_graph_score
            )

            hybrid_scores[tool_id] = hybrid_score

        return hybrid_scores

    def _convert_to_tools(self, tool_scores: List[Tuple[str, float]]) -> List[Tool]:
        """Convert tool IDs to Tool objects.

        Args:
            tool_scores: List of (tool_id, score) tuples

        Returns:
            List of Tool objects
        """
        tools = []

        for tool_id, score in tool_scores:
            if "::" not in tool_id:
                continue

            server_name, tool_name = tool_id.split("::", 1)

            try:
                results = self.vector_store.tools_collection.get(
                    ids=[tool_id], include=["metadatas"]
                )

                if results["metadatas"] and results["metadatas"][0]:
                    metadata = results["metadatas"][0]
                    description = metadata.get("description", "")
                else:
                    description = ""

                tool = Tool(
                    name=tool_name,
                    description=description,
                    inputSchema=create_minimal_tool_input_schema(),
                )
                tools.append(tool)

            except Exception:
                tool = Tool(
                    name=tool_name,
                    description=f"Tool from {server_name}",
                    inputSchema=create_minimal_tool_input_schema(),
                )
                tools.append(tool)

        return tools

    def set_scoring_weights(self, vector_weight: float, graph_weight: float) -> None:
        """Update the weights for hybrid scoring.

        Args:
            vector_weight: Weight for vector similarity (0.0 - 1.0)
            graph_weight: Weight for PageRank scores (0.0 - 1.0)
        """
        total_weight = vector_weight + graph_weight
        if total_weight > 0:
            self.vector_weight = vector_weight / total_weight
            self.graph_weight = graph_weight / total_weight
        else:
            self.vector_weight = 0.7
            self.graph_weight = 0.3

    def get_query_stats(self) -> Dict[str, int]:
        """Get statistics about the current query system state."""
        return {
            "total_servers": len(self.vector_store.get_all_servers()),
            "total_tools": len(self.vector_store.get_all_tools()),
            "graph_stats": self.tool_graph.get_graph_stats(),
            "vector_weight": self.vector_weight,
            "graph_weight": self.graph_weight,
        }

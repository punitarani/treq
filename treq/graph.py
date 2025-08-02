import networkx as nx
from typing import Dict, List, Set, Optional
from collections import defaultdict

from treq.schema import MCPServerWithEmbedding


class ToolGraph:
    """NetworkX-based graph for MCP servers and tools with PageRank scoring."""

    def __init__(self):
        """Initialize directed graph for server-tool relationships."""
        self.graph = nx.DiGraph()
        self.server_nodes: Set[str] = set()
        self.tool_nodes: Set[str] = set()
        self.server_to_tools: Dict[str, List[str]] = defaultdict(list)

    def add_server(self, server: MCPServerWithEmbedding) -> None:
        """Add a server and its tools to the graph."""
        server_name = server.name

        self.graph.add_node(
            server_name,
            node_type="server",
            description=server.description or "",
            tool_count=len(server.tools),
        )
        self.server_nodes.add(server_name)

        for tool in server.tools:
            tool_id = f"{server_name}::{tool.name}"

            self.graph.add_node(
                tool_id,
                node_type="tool",
                name=tool.name,
                description=tool.description or "",
                server_name=server_name,
            )
            self.tool_nodes.add(tool_id)

            self.graph.add_edge(server_name, tool_id, edge_type="provides")

            self.server_to_tools[server_name].append(tool_id)

    def add_tool_similarity_edges(self, similarity_threshold: float = 0.7) -> None:
        """Add edges between similar tools based on description similarity.

        Note: Placeholder for future enhancement.
        """
        pass

    def compute_pagerank(
        self, personalization: Optional[Dict[str, float]] = None
    ) -> Dict[str, float]:
        """Compute PageRank scores for all nodes in the graph."""
        if len(self.graph.nodes()) == 0:
            return {}

        try:
            return nx.pagerank(
                self.graph,
                personalization=personalization,
                alpha=0.85,
                max_iter=100,
                tol=1e-6,
            )
        except (nx.PowerIterationFailedConvergence, ZeroDivisionError):
            num_nodes = len(self.graph.nodes())
            return {node: 1.0 / num_nodes for node in self.graph.nodes()}

    def compute_personalized_pagerank(self, seed_nodes: List[str]) -> Dict[str, float]:
        """Compute Personalized PageRank starting from seed nodes."""
        if not seed_nodes or len(self.graph.nodes()) == 0:
            return {}

        personalization = {}
        seed_weight = 1.0 / len(seed_nodes)

        for node in self.graph.nodes():
            personalization[node] = seed_weight if node in seed_nodes else 0.0

        return self.compute_pagerank(personalization)

    def get_tool_scores(
        self, query_candidates: List[str], use_personalized: bool = True
    ) -> Dict[str, float]:
        """Get PageRank-based scores for tools, optionally personalized to query candidates.

        Args:
            query_candidates: List of tool IDs from vector search
            use_personalized: Whether to use personalized PageRank

        Returns:
            Dict mapping tool_id to PageRank score
        """
        if use_personalized and query_candidates:
            all_scores = self.compute_personalized_pagerank(query_candidates)
        else:
            all_scores = self.compute_pagerank()

        tool_scores = {
            node: score for node, score in all_scores.items() if node in self.tool_nodes
        }

        return tool_scores

    def get_server_scores(self, query_candidates: List[str] = None) -> Dict[str, float]:
        """Get PageRank-based scores for servers."""
        if query_candidates:
            all_scores = self.compute_personalized_pagerank(query_candidates)
        else:
            all_scores = self.compute_pagerank()

        server_scores = {
            node: score
            for node, score in all_scores.items()
            if node in self.server_nodes
        }

        return server_scores

    def get_neighbors(self, node: str, depth: int = 1) -> Set[str]:
        """Get neighboring nodes within specified depth."""
        if node not in self.graph:
            return set()

        neighbors = {node}
        current_level = {node}

        for _ in range(depth):
            next_level = set()
            for n in current_level:
                next_level.update(self.graph.neighbors(n))
                next_level.update(self.graph.predecessors(n))

            neighbors.update(next_level)
            current_level = next_level - neighbors

        return neighbors - {node}

    def get_server_tools(self, server_name: str) -> List[str]:
        """Get all tool IDs for a specific server."""
        return self.server_to_tools.get(server_name, [])

    def get_all_servers(self) -> List[str]:
        """Get all server names in the graph."""
        return list(self.server_nodes)

    def get_all_tools(self) -> List[str]:
        """Get all tool IDs in the graph."""
        return list(self.tool_nodes)

    def remove_server(self, server_name: str) -> None:
        """Remove a server and all its tools from the graph."""
        if server_name not in self.server_nodes:
            return

        tools_to_remove = self.server_to_tools.get(server_name, [])

        if server_name in self.graph:
            self.graph.remove_node(server_name)
        self.server_nodes.discard(server_name)

        for tool_id in tools_to_remove:
            if tool_id in self.graph:
                self.graph.remove_node(tool_id)
            self.tool_nodes.discard(tool_id)

        del self.server_to_tools[server_name]

    def clear_all(self) -> None:
        """Clear all data from the graph."""
        self.graph.clear()
        self.server_nodes.clear()
        self.tool_nodes.clear()
        self.server_to_tools.clear()

    def get_graph_stats(self) -> Dict[str, int]:
        """Get basic statistics about the graph."""
        return {
            "total_nodes": len(self.graph.nodes()),
            "total_edges": len(self.graph.edges()),
            "server_nodes": len(self.server_nodes),
            "tool_nodes": len(self.tool_nodes),
            "servers": len(self.server_to_tools),
        }

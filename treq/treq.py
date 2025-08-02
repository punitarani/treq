from mcp.types import Tool
from typing import List

from treq.models import MCPServer
from treq.vector import VectorStore
from treq.graph import ToolGraph
from treq.register import ServerRegistrar
from treq.query import ToolQueryEngine


class Treq:
    """Main TReQ interface for hybrid semantic + graph tool retrieval."""

    def __init__(self, persist_directory: str = "./chroma_db"):
        """Initialize TReQ with vector store and graph components.

        Args:
            persist_directory: Directory for ChromaDB persistence
        """
        self.vector_store = VectorStore(persist_directory)
        self.tool_graph = ToolGraph()
        self.registrar = ServerRegistrar(self.vector_store, self.tool_graph)
        self.query_engine = ToolQueryEngine(self.vector_store, self.tool_graph)

        self._rebuild_graph_from_storage()

    def register_server(self, server: MCPServer) -> None:
        """Register an MCP server with its tools for hybrid search.

        Args:
            server: MCPServer instance to register
        """
        self.registrar.register_server(server)

    def register_servers(self, servers: List[MCPServer]) -> None:
        """Register multiple MCP servers efficiently.

        Args:
            servers: List of MCPServer instances to register
        """
        self.registrar.register_servers(servers)

    def unregister_server(self, server_name: str) -> None:
        """Remove a server and its tools from the system.

        Args:
            server_name: Name of the server to remove
        """
        self.registrar.unregister_server(server_name)

    def list_servers(self) -> List[str]:
        """List all registered server names.

        Returns:
            List of server names
        """
        return self.vector_store.get_all_servers()

    def list_tools(self) -> List[Tool]:
        """List all registered tools across all servers.

        Returns:
            List of Tool objects
        """
        tool_ids = self.vector_store.get_all_tools()
        tool_scores = [(tool_id, 1.0) for tool_id in tool_ids]
        return self.query_engine._convert_to_tools(tool_scores)

    def list_server_tools(self, server_name: str) -> List[Tool]:
        """List all tools for a specific server.

        Args:
            server_name: Name of the server

        Returns:
            List of Tool objects for the server, or empty list if server not found
        """
        if server_name not in self.vector_store.get_all_servers():
            return []

        return self.query_engine.get_server_tools(server_name)

    def search_tools(self, query: str, n_results: int = 10) -> List[Tool]:
        """Search for tools using hybrid semantic + graph ranking.

        Args:
            query: Search query describing the desired tool functionality
            n_results: Maximum number of tools to return

        Returns:
            List of Tool objects ranked by relevance
        """
        if not query or not query.strip():
            return []

        return self.query_engine.search_tools(query, n_results)

    def search_servers(self, query: str, n_results: int = 5) -> List[str]:
        """Search for servers using semantic similarity.

        Args:
            query: Search query describing desired server functionality
            n_results: Maximum number of server names to return

        Returns:
            List of server names ranked by relevance
        """
        if not query or not query.strip():
            return []

        return self.query_engine.search_servers(query, n_results)

    def configure_scoring(
        self, vector_weight: float = 0.7, graph_weight: float = 0.3
    ) -> None:
        """Configure the weights for hybrid scoring.

        Args:
            vector_weight: Weight for vector similarity (0.0 - 1.0)
            graph_weight: Weight for PageRank scores (0.0 - 1.0)
        """
        self.query_engine.set_scoring_weights(vector_weight, graph_weight)

    def get_system_stats(self) -> dict:
        """Get comprehensive statistics about the TReQ system.

        Returns:
            Dictionary with system statistics
        """
        registration_stats = self.registrar.get_registration_stats()
        query_stats = self.query_engine.get_query_stats()

        return {
            "registration": registration_stats,
            "query_engine": query_stats,
            "system_ready": (
                registration_stats["vector_store"]["servers"] > 0
                and registration_stats["consistent"]
            ),
        }

    def clear_all_data(self) -> None:
        """Clear all registered servers and tools from the system."""
        self.registrar.clear_all_registrations()

    def _rebuild_graph_from_storage(self) -> None:
        """Rebuild graph from persisted vector store data."""
        try:
            server_names = self.vector_store.get_all_servers()

            if not server_names:
                return

            for server_name in server_names:
                tool_ids = self.vector_store.get_server_tools(server_name)

                server_results = self.vector_store.servers_collection.get(
                    ids=[server_name], include=["metadatas"]
                )

                if server_results["metadatas"] and server_results["metadatas"][0]:
                    server_metadata = server_results["metadatas"][0]
                    server_description = server_metadata.get("description", "")
                else:
                    server_description = ""

                self.tool_graph.graph.add_node(
                    server_name,
                    node_type="server",
                    description=server_description,
                    tool_count=len(tool_ids),
                )
                self.tool_graph.server_nodes.add(server_name)

                for tool_id in tool_ids:
                    tool_results = self.vector_store.tools_collection.get(
                        ids=[tool_id], include=["metadatas"]
                    )

                    if tool_results["metadatas"] and tool_results["metadatas"][0]:
                        tool_metadata = tool_results["metadatas"][0]
                        tool_name = tool_metadata.get("name", tool_id.split("::")[-1])
                        tool_description = tool_metadata.get("description", "")
                    else:
                        tool_name = tool_id.split("::")[-1]
                        tool_description = ""

                    self.tool_graph.graph.add_node(
                        tool_id,
                        node_type="tool",
                        name=tool_name,
                        description=tool_description,
                        server_name=server_name,
                    )
                    self.tool_graph.tool_nodes.add(tool_id)

                    self.tool_graph.graph.add_edge(
                        server_name, tool_id, edge_type="provides"
                    )

                    self.tool_graph.server_to_tools[server_name].append(tool_id)

        except Exception:
            self.tool_graph.clear_all()

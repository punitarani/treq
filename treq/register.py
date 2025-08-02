from mcp.types import Tool
from typing import List

from treq.models import MCPServer as MCPServerModel
from treq.schema import MCPServer, MCPServerWithEmbedding
from treq.embed import embed_server
from treq.vector import VectorStore
from treq.graph import ToolGraph
from treq.utils import mcp_input_schema_to_json_schema, mcp_output_schema_to_json_schema


class ServerRegistrar:
    """Handles registration of MCP servers with both vector and graph storage."""

    def __init__(self, vector_store: VectorStore, tool_graph: ToolGraph):
        """Initialize with vector store and graph instances."""
        self.vector_store = vector_store
        self.tool_graph = tool_graph

    def register_server(self, server: MCPServerModel) -> None:
        """Register an MCP server with embeddings in both vector store and graph.

        Args:
            server: MCPServerModel instance to register
        """
        schema_server = self._convert_to_schema(server)

        embedded_server = embed_server(schema_server)

        self._store_in_vector_db(embedded_server)

        self._store_in_graph(embedded_server)

    def register_servers(self, servers: List[MCPServerModel]) -> None:
        """Register multiple servers efficiently."""
        for server in servers:
            self.register_server(server)

    def unregister_server(self, server_name: str) -> None:
        """Remove a server from both vector store and graph."""
        self.vector_store.remove_server(server_name)
        self.tool_graph.remove_server(server_name)

    def _convert_to_schema(self, server: MCPServerModel) -> MCPServer:
        """Convert MCPServerModel to schema MCPServer format."""
        name = server.qualified_name or server.display_name or "unknown"
        description = server.description or ""

        tools = []
        for mcp_tool in server.tools:
            input_schema = mcp_input_schema_to_json_schema(mcp_tool.input_schema)
            output_schema = mcp_output_schema_to_json_schema(mcp_tool.output_schema)

            tool = Tool(
                name=mcp_tool.name,
                description=mcp_tool.description or "",
                inputSchema=input_schema,
                outputSchema=output_schema,
            )
            tools.append(tool)

        return MCPServer(name=name, description=description, tools=tools)

    def _store_in_vector_db(self, embedded_server: MCPServerWithEmbedding) -> None:
        """Store embedded server and tools in ChromaDB."""
        self.vector_store.add_server(embedded_server)

        for tool in embedded_server.tools:
            self.vector_store.add_tool(tool, embedded_server.name)

    def _store_in_graph(self, embedded_server: MCPServerWithEmbedding) -> None:
        """Store embedded server and tools in NetworkX graph."""
        self.tool_graph.add_server(embedded_server)

    def get_registration_stats(self) -> dict:
        """Get statistics about registered servers and tools."""
        vector_servers = len(self.vector_store.get_all_servers())
        vector_tools = len(self.vector_store.get_all_tools())
        graph_stats = self.tool_graph.get_graph_stats()

        return {
            "vector_store": {"servers": vector_servers, "tools": vector_tools},
            "graph": graph_stats,
            "consistent": (
                vector_servers == graph_stats["server_nodes"]
                and vector_tools == graph_stats["tool_nodes"]
            ),
        }

    def clear_all_registrations(self) -> None:
        """Clear all registered servers and tools from both stores."""
        self.vector_store.clear_all()
        self.tool_graph.clear_all()

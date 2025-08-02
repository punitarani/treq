import chromadb
from typing import List, Tuple

from treq.schema import MCPServerWithEmbedding, ToolWithEmbedding


class VectorStore:
    """ChromaDB-based vector storage for MCP servers and tools."""

    def __init__(self, persist_directory: str = "./chroma_db"):
        """Initialize ChromaDB client with persistent storage."""
        self.client = chromadb.PersistentClient(path=persist_directory)
        self.servers_collection = self.client.get_or_create_collection(
            name="mcp_servers", metadata={"hnsw:space": "cosine"}
        )
        self.tools_collection = self.client.get_or_create_collection(
            name="mcp_tools", metadata={"hnsw:space": "cosine"}
        )

    def add_server(self, server: MCPServerWithEmbedding) -> None:
        """Add a server with its embedding to the vector store."""
        self.servers_collection.add(
            embeddings=[server.serialize()],
            documents=[server.description or ""],
            metadatas=[
                {
                    "name": server.name,
                    "description": server.description or "",
                    "tool_count": len(server.tools),
                }
            ],
            ids=[server.name],
        )

    def add_tool(self, tool: ToolWithEmbedding, server_name: str) -> None:
        """Add a tool with its embedding to the vector store."""
        tool_id = f"{server_name}::{tool.name}"
        self.tools_collection.add(
            embeddings=[tool.serialize()],
            documents=[tool.description or ""],
            metadatas=[
                {
                    "name": tool.name,
                    "description": tool.description or "",
                    "server_name": server_name,
                    "tool_id": tool_id,
                }
            ],
            ids=[tool_id],
        )

    def search_servers(
        self, query_embedding: List[float], n_results: int = 10
    ) -> List[Tuple[str, float]]:
        """Search for similar servers using vector similarity."""
        results = self.servers_collection.query(
            query_embeddings=[query_embedding], n_results=n_results
        )

        server_scores = []
        if results["ids"] and results["distances"]:
            for server_id, distance in zip(results["ids"][0], results["distances"][0]):
                similarity = 1.0 - distance
                server_scores.append((server_id, similarity))

        return server_scores

    def search_tools(
        self, query_embedding: List[float], n_results: int = 20
    ) -> List[Tuple[str, str, float]]:
        """Search for similar tools using vector similarity.

        Returns:
            List of (tool_id, server_name, similarity_score) tuples
        """
        results = self.tools_collection.query(
            query_embeddings=[query_embedding], n_results=n_results
        )

        tool_scores = []
        if results["ids"] and results["distances"] and results["metadatas"]:
            for tool_id, distance, metadata in zip(
                results["ids"][0], results["distances"][0], results["metadatas"][0]
            ):
                similarity = 1.0 - distance
                server_name = metadata.get("server_name", "")
                tool_scores.append((tool_id, server_name, similarity))

        return tool_scores

    def get_server_tools(self, server_name: str) -> List[str]:
        """Get all tool IDs for a specific server."""
        results = self.tools_collection.get(where={"server_name": server_name})
        return results["ids"] if results["ids"] else []

    def get_all_servers(self) -> List[str]:
        """Get all server names in the vector store."""
        results = self.servers_collection.get()
        return results["ids"] if results["ids"] else []

    def get_all_tools(self) -> List[str]:
        """Get all tool IDs in the vector store."""
        results = self.tools_collection.get()
        return results["ids"] if results["ids"] else []

    def remove_server(self, server_name: str) -> None:
        """Remove a server and all its tools from the vector store."""
        self.servers_collection.delete(ids=[server_name])

        tool_ids = self.get_server_tools(server_name)
        if tool_ids:
            self.tools_collection.delete(ids=tool_ids)

    def clear_all(self) -> None:
        """Clear all data from the vector store."""
        self.client.delete_collection("mcp_servers")
        self.client.delete_collection("mcp_tools")
        self.servers_collection = self.client.create_collection(
            name="mcp_servers", metadata={"hnsw:space": "cosine"}
        )
        self.tools_collection = self.client.create_collection(
            name="mcp_tools", metadata={"hnsw:space": "cosine"}
        )

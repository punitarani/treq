from mcp.types import Tool
from pydantic import BaseModel, ConfigDict
import torch


class MCPServer(BaseModel):
    name: str
    description: str | None = None
    tools: list[Tool] = []


class ToolWithEmbedding(Tool):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    embedding: torch.Tensor

    def serialize(self) -> list[float]:
        """Convert embedding tensor to list."""
        return self.embedding.tolist()


class MCPServerWithEmbedding(MCPServer):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    tools: list[ToolWithEmbedding]
    embedding: torch.Tensor

    def serialize(self) -> list[float]:
        """Convert embedding tensor to list."""
        return self.embedding.tolist()

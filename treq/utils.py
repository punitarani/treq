import torch
from typing import Dict, Any, Optional
from treq.models import MCPInputSchema, MCPOutputSchema


def tensor_to_list(tensor: torch.Tensor) -> list[float]:
    """Utility function to convert torch.Tensor to list[float] for ChromaDB."""
    return tensor.tolist()


def list_to_tensor(embedding_list: list[float]) -> torch.Tensor:
    """Utility function to convert list[float] back to torch.Tensor."""
    return torch.tensor(embedding_list)


def mcp_input_schema_to_json_schema(
    mcp_schema: Optional[MCPInputSchema],
) -> Dict[str, Any]:
    """Convert MCPInputSchema to JSON Schema dict format."""
    if mcp_schema is None:
        return {"type": "object", "properties": {}, "required": []}

    json_schema = {
        "type": mcp_schema.type,
        "properties": mcp_schema.properties,
    }

    if mcp_schema.required:
        json_schema["required"] = mcp_schema.required

    if mcp_schema.description:
        json_schema["description"] = mcp_schema.description

    return json_schema


def mcp_output_schema_to_json_schema(
    mcp_schema: Optional[MCPOutputSchema],
) -> Optional[Dict[str, Any]]:
    """Convert MCPOutputSchema to JSON Schema dict format."""
    if mcp_schema is None:
        return None

    json_schema = {
        "type": mcp_schema.type,
        "properties": mcp_schema.properties,
    }

    if mcp_schema.required:
        json_schema["required"] = mcp_schema.required

    if mcp_schema.description:
        json_schema["description"] = mcp_schema.description

    return json_schema


def create_minimal_tool_input_schema() -> Dict[str, Any]:
    """Create a minimal valid JSON Schema for tools with unknown input requirements."""
    return {
        "type": "object",
        "properties": {},
        "required": [],
        "description": "Tool parameters",
    }

from datetime import datetime
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field, ConfigDict


class MCPInputSchema(BaseModel):
    """Represents the input schema for an MCP tool."""

    model_config = ConfigDict(extra="allow")

    type: str
    properties: Dict[str, Any] = Field(default_factory=dict)
    required: Optional[List[str]] = None
    description: Optional[str] = None


class MCPOutputSchema(BaseModel):
    """Represents the output schema for an MCP tool."""

    model_config = ConfigDict(extra="allow")

    type: str
    properties: Dict[str, Any] = Field(default_factory=dict)
    required: Optional[List[str]] = None
    description: Optional[str] = None


class MCPTool(BaseModel):
    """Represents an MCP tool with its schemas."""

    model_config = ConfigDict(extra="allow")

    name: str
    description: Optional[str] = None
    input_schema: Optional[MCPInputSchema] = None
    output_schema: Optional[MCPOutputSchema] = None


class MCPConnection(BaseModel):
    """Represents a connection configuration for an MCP server."""

    model_config = ConfigDict(extra="allow")

    type: str
    url: Optional[str] = None
    config_schema: Optional[Dict[str, Any]] = None


class MCPSecurity(BaseModel):
    """Represents security information for an MCP server."""

    model_config = ConfigDict(extra="allow")

    scan_passed: bool = False
    scan_date: Optional[datetime] = None
    vulnerabilities: List[str] = Field(default_factory=list)


class MCPServer(BaseModel):
    """MCP server with metadata, tools, and configuration."""

    model_config = ConfigDict(extra="allow")

    qualified_name: Optional[str] = None
    display_name: Optional[str] = None
    description: Optional[str] = None

    use_count: int = 0
    remote: bool = True
    created_at: Optional[datetime] = None
    homepage: Optional[str] = None
    icon_url: Optional[str] = None

    deployment_url: Optional[str] = None
    connections: List[MCPConnection] = Field(default_factory=list)
    security: Optional[MCPSecurity] = None
    tools: List[MCPTool] = Field(default_factory=list)

    tags: List[str] = Field(default_factory=list)
    version: Optional[str] = None
    author: Optional[str] = None
    license: Optional[str] = None

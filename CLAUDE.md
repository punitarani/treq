# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Development Commands

### Data Management
- `python scripts/scrape_servers.py` - Download MCP servers and their tools from Smithery API
  - `--force` - Force re-download all data
  - `--details-only` - Only download server details (skip basic server list)
  - Requires `SMITHERY_API_KEY` environment variable
- `python scripts/validate_downloaded_data.py` - Validate downloaded server and tool data

### Code Quality
- `ruff check` - Run linting (configured in pyproject.toml dev dependencies)
- `ruff format` - Format code
- Python 3.13+ required

### Running Examples
- `python examples/embed.py` - Example of embedding functionality

## Architecture Overview

### Core Components

**treq/** - Main package implementing MCP tool ranking and retrieval
- `treq.py` - Main Treq class interface (currently stub implementations)
- `models.py` - Pydantic models for MCP servers, tools, connections, and schemas
- `vector.py` - Vector search functionality (currently minimal)
- `graph.py` - Graph-based ranking algorithms
- `embed.py` - Text embedding utilities
- `query.py` - Query processing logic
- `register.py` - Server registration functionality
- `schema.py` - Schema definitions

### Data Models

The system uses a comprehensive data model hierarchy:
- `MCPServer` - Represents MCP servers with metadata, tools, and configuration
- `MCPTool` - Individual tools with input/output schemas
- `MCPConnection` - Connection configurations for servers
- `MCPSecurity` - Security scan information
- Input/Output schemas for tool validation

### Data Storage

**data/** directory contains:
- `servers.jsonl` - Line-delimited JSON of MCP servers from Smithery API
- `servers_details.json` - Detailed server information including tools
- `servers_tools.json` - Extracted tool information

### Technology Stack

**Dependencies (pyproject.toml):**
- `chromadb` - Vector database for embeddings
- `networkx` - Graph algorithms and analysis
- `sentence-transformers` - Text embeddings
- `scikit-learn` - ML utilities
- `pydantic` - Data validation and serialization
- `mcp` - Model Context Protocol

**Dev Dependencies:**
- `ruff` - Fast Python linter and formatter
- `requests` - HTTP client for API calls
- `tqdm` - Progress bars
- `matplotlib` - Plotting (for analysis)

### Key Design Patterns

1. **Hybrid Search Architecture** - Combines semantic vector search with graph-based ranking
2. **Incremental Data Loading** - JSONL format allows streaming large datasets
3. **Pydantic Models** - Type-safe data handling throughout the system
4. **API-First Design** - Built to work with MCP server registry APIs

### Data Flow

1. **Data Acquisition** - `scrape_servers.py` fetches servers and tools from Smithery API
2. **Indexing** - Tools are embedded and indexed for semantic search
3. **Graph Construction** - Server-tool relationships form a graph for ranking
4. **Query Processing** - Combines vector similarity with graph-based importance scoring
5. **Tool Retrieval** - Returns ranked tools relevant to user queries

## Environment Setup

Create `.env` file with:
```
SMITHERY_API_KEY=your_api_key_here
```

## Project Context

This implements a "PageRank for MCP tools" - solving the discovery problem as MCP (Model Context Protocol) adoption grows. The system addresses prompt bloat by intelligently filtering thousands of available tools down to the most relevant ones for any given query, combining semantic search with graph-based ranking algorithms.
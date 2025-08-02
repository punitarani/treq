"""TReQ: Tool Ranking and Query system for MCP.

Provides hybrid semantic + graph-based ranking for MCP tool discovery.
"""
import os
from .treq import Treq

ENV = os.getenv("ENV", "prd")

if ENV == "dev":
    from dotenv import load_dotenv
    load_dotenv()

__all__ = ["Treq"]

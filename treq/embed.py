from mcp.types import Tool
from transformers import AutoTokenizer, AutoModel
import torch
import torch.nn.functional as F
from typing import Tuple
from pathlib import Path

from treq.schema import MCPServer, MCPServerWithEmbedding, ToolWithEmbedding

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
LOCAL_MODEL_DIR = Path(__file__).parent.joinpath("models", "all-MiniLM-L6-v2")

_MODEL_CACHE = {"tokenizer": None, "model": None}


def embed_server(server: MCPServer) -> MCPServerWithEmbedding:
    """Generate embeddings for server and all its tools.

    Args:
        server: MCPServer to embed

    Returns:
        Server object with embeddings
    """
    server_data = server.model_dump(exclude={"tools"})

    return MCPServerWithEmbedding(
        **server_data,
        embedding=embed_texts([server.description or ""])[0],
        tools=[embed_tool(tool) for tool in server.tools],
    )


def get_model() -> Tuple[AutoTokenizer, AutoModel]:
    """Load and cache sentence transformer model.

    Returns:
        Tuple of (tokenizer, model)
    """
    if _MODEL_CACHE["tokenizer"] is not None and _MODEL_CACHE["model"] is not None:
        return _MODEL_CACHE["tokenizer"], _MODEL_CACHE["model"]

    print("🔄 Loading sentence transformer model...")

    try:
        if LOCAL_MODEL_DIR.exists() and any(LOCAL_MODEL_DIR.iterdir()):
            print(f"📁 Loading model from local directory: {LOCAL_MODEL_DIR}")
            tokenizer = AutoTokenizer.from_pretrained(str(LOCAL_MODEL_DIR))
            model = AutoModel.from_pretrained(str(LOCAL_MODEL_DIR))
            print("✅ Model loaded from local directory")
        else:
            print(
                f"📥 Local model not found, downloading from HuggingFace Hub: {MODEL_NAME}"
            )
            print("💡 Run 'python scripts/download_model.py' to download model locally")
            tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
            model = AutoModel.from_pretrained(MODEL_NAME)
            print("✅ Model loaded from HuggingFace Hub")

        _MODEL_CACHE["tokenizer"] = tokenizer
        _MODEL_CACHE["model"] = model

        return tokenizer, model

    except Exception as e:
        print(f"❌ Error loading model: {e}")
        raise RuntimeError(f"Failed to load sentence transformer model: {e}")


def embed_tool(tool: Tool) -> ToolWithEmbedding:
    """Generate embedding for a tool using its description.

    Args:
        tool: Tool to embed

    Returns:
        Tool object with embedding
    """
    return ToolWithEmbedding(
        **tool.model_dump(),
        embedding=embed_texts([tool.description or ""])[0],
    )


def embed_texts(texts: list[str]) -> list[torch.Tensor]:
    """Generate embeddings for a list of texts.

    Args:
        texts: List of input strings to embed

    Returns:
        List of embedding vectors
    """

    def mean_pooling(model_output: torch.Tensor, attention_mask: torch.Tensor):
        """Perform mean pooling on token embeddings with attention mask."""
        token_embeddings = model_output[0]

        input_mask_expanded = (
            attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
        )

        return torch.sum(token_embeddings * input_mask_expanded, 1) / torch.clamp(
            input_mask_expanded.sum(1), min=1e-9
        )

    tokenizer, model = get_model()

    encoded_input = tokenizer(texts, padding=True, truncation=True, return_tensors="pt")

    with torch.no_grad():
        model_output = model(**encoded_input)

    sentence_embeddings = mean_pooling(model_output, encoded_input["attention_mask"])

    sentence_embeddings = F.normalize(sentence_embeddings, p=2, dim=1)

    return sentence_embeddings

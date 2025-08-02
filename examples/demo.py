import json
import argparse
import shutil
from pathlib import Path
from tqdm import tqdm

from pydantic import ValidationError
from treq.models import MCPServer
from treq import Treq

DATA_DIR = Path(__file__).parents[1].joinpath("data")
DATA_DIR.mkdir(parents=True, exist_ok=True)

SERVERS_FILE = DATA_DIR.joinpath("servers.jsonl")
SERVERS_DETAILS_FILE = DATA_DIR.joinpath("servers_details.json")

PROJECT_DIR = Path(__file__).parents[1]
CHROMA_DB_DIR = PROJECT_DIR / "chroma_db"

TARGET_SERVERS = [
    "@browserbasehq/mcp-browserbase",
    "exa",
    "@wonderwhy-er/desktop-commander",
    "@supabase-community/supabase-mcp",
    "@redis/mcp-redis",
    "@upstash/context7-mcp",
    "@smithery/toolbox",
    "@hugeicons/mcp-server",
    "@sourcebot-dev/sourcebot",
    "@clay-inc/clay-mcp",
]


def load():
    """Load and register MCP servers with TReQ."""
    print("🔄 Loading MCP servers...")

    if not SERVERS_DETAILS_FILE.exists():
        print(f"❌ Server details file not found: {SERVERS_DETAILS_FILE}")
        print("Please run the data scraping script first.")
        return

    with open(SERVERS_DETAILS_FILE) as f:
        servers_details = json.load(f)

    all_servers = servers_details

    if not all_servers:
        print("❌ No servers found in data")
        return

    print(f"📦 Found {len(all_servers)} total servers available")

    server_names = list(all_servers.keys())
    print("🎯 Example servers include:")
    for i, server_name in enumerate(server_names[:10]):
        print(f"   • {server_name}")
    if len(server_names) > 10:
        print(f"   ... and {len(server_names) - 10} more servers")

    validation_errors = []
    for server_id, server in tqdm(all_servers.items(), desc="Validating servers"):
        try:
            MCPServer.model_validate(server)
        except ValidationError as e:
            validation_errors.append(server_id)
            print(f"❌ Error validating server {server_id}: {e}")

    if validation_errors:
        print(f"❌ Found {len(validation_errors)} validation errors")
        print("⚠️  Continuing with valid servers...")

    # Initialize TReQ and register servers
    print("🚀 Initializing TReQ...")
    treq = Treq()

    registered_count = 0
    for server_id, server in tqdm(all_servers.items(), desc="Registering servers"):
        if server_id in validation_errors:
            continue
        try:
            treq.register_server(MCPServer.model_validate(server))
            registered_count += 1
        except Exception as e:
            print(f"❌ Error registering server {server_id}: {e}")

    registered_servers = treq.list_servers()
    print(f"✅ Successfully registered {len(registered_servers)} servers")
    print(f"📊 TReQ stats: {treq.get_system_stats()}")

    return treq


def query():
    """Test queries against registered MCP servers."""
    print("🔍 Testing TReQ queries...")

    treq = Treq()

    servers = treq.list_servers()
    if not servers:
        print("❌ No servers found. Please run with --load first.")
        return

    print(f"📦 Found {len(servers)} registered servers")

    test_queries = [
        "run a virtual browser and perform actions",
        "read the supabase database tables",
        "search the web for recent news and information",
        "manage files and folders on my desktop computer",
        "store and retrieve data from redis cache",
        "find vector embeddings and semantic search tools",
        "get icons and graphic design elements",
        "analyze source code and find bugs",
        "send emails and manage communications",
        "create and edit documents and text files",
        "schedule meetings and manage calendar events",
        "work with JSON and XML data formats",
    ]

    print("\n🧪 Running test queries...")
    for i, query in enumerate(test_queries, 1):
        print(f"\n{i}. Query: '{query}'")
        print("-" * 60)

        try:
            tools = treq.search_tools(query, n_results=3)

            if tools:
                print(f"✅ Found {len(tools)} relevant tools:")
                for j, tool in enumerate(tools, 1):
                    print(f"   {j}. {tool.name}")
                    if tool.description:
                        desc = (
                            tool.description[:100] + "..."
                            if len(tool.description) > 100
                            else tool.description
                        )
                        print(f"      📝 {desc}")
            else:
                print("❌ No tools found")

        except Exception as e:
            print(f"❌ Error during query: {e}")

    print("\n📊 Final TReQ Statistics:")
    stats = treq.get_system_stats()
    print(f"   • Servers: {stats['registration']['vector_store']['servers']}")
    print(f"   • Tools: {stats['registration']['vector_store']['tools']}")
    print(f"   • System Ready: {stats['system_ready']}")


def clear():
    """Clear TReQ data (ChromaDB and NetworkX graph) but keep embedding model."""
    print("🧹 Clearing TReQ data...")

    items_to_clear = []
    if CHROMA_DB_DIR.exists():
        items_to_clear.append(f"ChromaDB directory: {CHROMA_DB_DIR}")

    if not items_to_clear:
        print("✅ No TReQ data found to clear")
        return

    print("📂 Found the following data to clear:")
    for item in items_to_clear:
        print(f"   • {item}")

    print("\n⚠️  This will permanently delete all registered servers and tools")
    print("💡 The embedding model will be preserved")

    try:
        if CHROMA_DB_DIR.exists():
            print("🗑️  Removing ChromaDB directory...")
            shutil.rmtree(CHROMA_DB_DIR)
            print("✅ ChromaDB directory removed")

        print("✅ NetworkX graph will be cleared on next TReQ initialization")

        print("\n🎉 TReQ data cleared successfully!")
        print("💡 Run with --load to register servers again")

    except Exception as e:
        print(f"❌ Error clearing data: {e}")


def main():
    """Main function with argument parsing."""
    parser = argparse.ArgumentParser(
        description="TReQ Demo - MCP Tool Ranking and Retrieval"
    )
    parser.add_argument(
        "--load", action="store_true", help="Load and register MCP servers"
    )
    parser.add_argument("--query", action="store_true", help="Run test queries")
    parser.add_argument(
        "--clear", action="store_true", help="Clear TReQ data (keeps embedding model)"
    )

    args = parser.parse_args()

    if args.load:
        treq = load()
        if treq:
            print("✅ Loading completed successfully!")
            print("💡 Run with --query to test search functionality")
    elif args.query:
        query()
    elif args.clear:
        clear()
    else:
        print("TReQ Demo - MCP Tool Ranking and Retrieval")
        print("=" * 50)
        print("Usage:")
        print("  python demo.py --load     # Load and register ALL available servers")
        print("  python demo.py --query    # Test search queries")
        print("  python demo.py --clear    # Clear TReQ data (keeps model)")
        print(
            "\nThis demo will index ALL servers from the scraped data, not just a subset."
        )
        print(
            "Use --load to register all available MCP servers, then --query to test searches."
        )


if __name__ == "__main__":
    main()

import json
import os
from pathlib import Path
import sys

from dotenv import load_dotenv
import requests
from tqdm import tqdm


load_dotenv()

SMITHERY_API_KEY = os.getenv("SMITHERY_API_KEY")
assert SMITHERY_API_KEY, "SMITHERY_API_KEY is not set"

DATA_DIR = Path(__file__).parents[1].joinpath("data")
DATA_DIR.mkdir(parents=True, exist_ok=True)

SERVERS_FILE = DATA_DIR.joinpath("servers.jsonl")
SERVERS_DETAILS_FILE = DATA_DIR.joinpath("servers_details.json")


def load_existing_servers() -> list[dict]:
    """Load existing servers from JSONL file."""
    servers = []
    if SERVERS_FILE.exists():
        file_size = SERVERS_FILE.stat().st_size

        with open(SERVERS_FILE, "r") as f:
            with tqdm(
                total=file_size,
                unit="Bytes",
                unit_scale=True,
                desc="Loading existing servers",
            ) as pbar:
                for line in f:
                    line = line.strip()
                    if line:
                        servers.append(json.loads(line))
                    pbar.update(len(line.encode("utf-8")) + 1)  # +1 for newline

                pbar.set_description(f"✅ Loaded {len(servers)} servers")
    return servers


def append_servers_jsonl(new_servers: list[dict]) -> None:
    """Append new servers to JSONL file (one server per line)."""
    with open(SERVERS_FILE, "a") as f:
        for server in new_servers:
            f.write(json.dumps(server) + "\n")


def download_servers(force_refresh: bool = False) -> list[dict]:
    """Download all servers from Smithery API with pagination and store incrementally."""
    url = "https://registry.smithery.ai/servers"
    headers = {"Authorization": f"Bearer {SMITHERY_API_KEY}"}

    existing_servers = load_existing_servers()
    if existing_servers and not force_refresh:
        tqdm.write(
            f"📁 Found {len(existing_servers)} existing servers, skipping download"
        )
        tqdm.write("💡 Use --force to re-download")
        return existing_servers

    if existing_servers and force_refresh:
        SERVERS_FILE.unlink(missing_ok=True)

    current_page = 1
    total_pages = None
    all_servers_count = 0

    desc = "🔄 Force refresh" if existing_servers else "🆕 Fresh download"
    pbar = tqdm(desc=f"{desc} - Initializing", unit="page")

    try:
        while True:
            pbar.set_description(f"{desc} - Fetching page {current_page}")

            params = {"page": current_page}
            response = requests.get(url, headers=headers, params=params)
            response.raise_for_status()

            data = response.json()
            servers = data.get("servers", [])
            pagination = data.get("pagination", {})

            if total_pages is None:
                total_pages = pagination.get("totalPages", 1)
                pbar.total = total_pages
                pbar.set_description(f"{desc} - Downloading servers")

            if servers:
                append_servers_jsonl(servers)
                all_servers_count += len(servers)

            pbar.set_postfix(
                {
                    "servers": all_servers_count,
                    "page_size": len(servers),
                    "progress": f"{current_page}/{total_pages}",
                }
            )
            pbar.update(1)

            if current_page >= total_pages:
                break

            current_page += 1

        pbar.set_description(
            f"✅ Downloaded {all_servers_count} servers from {total_pages} pages"
        )

    finally:
        pbar.close()

    all_servers = load_existing_servers()
    return all_servers


def load_existing_server_details() -> dict[str, dict]:
    """Load existing server details from JSON file."""
    server_details = {}
    if SERVERS_DETAILS_FILE.exists():
        file_size = SERVERS_DETAILS_FILE.stat().st_size

        with open(SERVERS_DETAILS_FILE, "r") as f:
            with tqdm(
                total=file_size,
                unit="Bytes",
                unit_scale=True,
                desc="Loading existing server details",
            ) as pbar:
                content = f.read()
                pbar.update(file_size)
                if content.strip():
                    server_details = json.loads(content)
                pbar.set_description(
                    f"✅ Loaded details for {len(server_details)} servers"
                )

    return server_details


def save_server_details(server_details: dict[str, dict]) -> None:
    """Save server details to JSON file."""
    with open(SERVERS_DETAILS_FILE, "w") as f:
        json.dump(server_details, f, indent=2)


def download_server_details(server_id: str) -> dict:
    """Download full server details including tools."""
    url = f"https://registry.smithery.ai/servers/{server_id}"
    headers = {"Authorization": f"Bearer {SMITHERY_API_KEY}"}

    response = requests.get(url, headers=headers)
    response.raise_for_status()

    return response.json()


def download_all_server_details(force_refresh: bool = False) -> dict[str, dict]:
    """Download full server details for all servers."""
    existing_details = load_existing_server_details()

    servers = load_existing_servers()
    if not servers:
        tqdm.write("❌ No servers found. Run download_servers() first.")
        return existing_details

    server_ids = [
        server.get("qualifiedName") for server in servers if server.get("qualifiedName")
    ]

    if existing_details and not force_refresh:
        missing_ids = [sid for sid in server_ids if sid not in existing_details]
        if not missing_ids:
            tqdm.write(
                f"📁 Found details for all {len(server_ids)} servers, skipping download"
            )
            tqdm.write("💡 Use --force to re-download")
            return existing_details

        tqdm.write(f"📁 Found details for {len(existing_details)} servers")
        tqdm.write(f"🔄 Downloading details for {len(missing_ids)} missing servers")
        server_ids = missing_ids

    if existing_details and force_refresh:
        tqdm.write(
            f"🔄 Force refresh: re-downloading details for all {len(server_ids)} servers"
        )
        existing_details = {}

    desc = "🔄 Force refresh" if force_refresh else "🆕 Downloading server details"
    pbar = tqdm(total=len(server_ids), desc=desc, unit="server")

    details_downloaded = 0
    try:
        for server_id in server_ids:
            pbar.set_description(f"{desc} - {server_id}")

            try:
                server_data = download_server_details(server_id)
                existing_details[server_id] = server_data
                details_downloaded += 1

                save_server_details(existing_details)

                tools_count = len(server_data.get("tools", []))
                pbar.set_postfix(
                    {
                        "downloaded": details_downloaded,
                        "tools_count": tools_count,
                        "total_servers": len(existing_details),
                    }
                )

            except Exception as e:
                tqdm.write(f"⚠️  Failed to download details for {server_id}: {e}")

            pbar.update(1)

        pbar.set_description(f"✅ Downloaded details for {details_downloaded} servers")

    finally:
        pbar.close()

    return existing_details


def main() -> None:
    """Download MCP servers and their detailed information.

    Usage:
        python scrape_servers.py                 # Download servers and details
        python scrape_servers.py --force         # Force re-download everything
        python scrape_servers.py --details-only  # Only download server details
    """

    if "--help" in sys.argv or "-h" in sys.argv:
        print("🤖 MCP Servers & Details Downloader")
        print("\nUsage:")
        print(
            "  python scrape_servers.py                 # Download servers and details"
        )
        print(
            "  python scrape_servers.py --force         # Force re-download everything"
        )
        print(
            "  python scrape_servers.py --details-only  # Only download server details"
        )
        print("  python scrape_servers.py --help          # Show this help")
        return

    force_refresh = "--force" in sys.argv or "-f" in sys.argv
    details_only = (
        "--details-only" in sys.argv or "--tools-only" in sys.argv
    )

    if not details_only:
        servers = download_servers(force_refresh=force_refresh)
    else:
        servers = load_existing_servers()

    server_details = download_all_server_details(force_refresh=force_refresh)

    remote_servers = sum(1 for server in servers if server.get("remote", False))
    local_servers = len(servers) - remote_servers

    total_tools = sum(
        len(details.get("tools", [])) for details in server_details.values()
    )
    servers_with_tools = sum(
        1 for details in server_details.values() if details.get("tools")
    )

    print("\n📊 Final Summary:")
    print(f"  ✅ Total servers: {len(servers):,}")
    print(f"  🌐 Remote servers: {remote_servers:,}")
    print(f"  🏠 Local servers: {local_servers:,}")
    print(f"  🔧 Servers with tools: {servers_with_tools:,}")
    print(f"  ⚒️  Total tools: {total_tools:,}")

    if servers:
        sorted_servers = sorted(
            servers, key=lambda x: x.get("useCount", 0), reverse=True
        )
        print("\n🔥 Top 5 most used servers:")
        for i, server in enumerate(sorted_servers[:5], 1):
            name = server.get("displayName", server.get("qualifiedName", "Unknown"))
            use_count = server.get("useCount", 0)
            server_id = server.get("qualifiedName", "")
            tools_count = len(server_details.get(server_id, {}).get("tools", []))
            print(f"  {i}. {name}: {use_count:,} uses ({tools_count} tools)")

    print(f"\n💾 Servers: {SERVERS_FILE}")
    print(f"📁 Size: {SERVERS_FILE.stat().st_size / 1024 / 1024:.2f} MB")
    print(f"💾 Server Details: {SERVERS_DETAILS_FILE}")
    if SERVERS_DETAILS_FILE.exists():
        print(f"📁 Size: {SERVERS_DETAILS_FILE.stat().st_size / 1024 / 1024:.2f} MB")
    else:
        print("📁 Size: 0.00 MB (not created yet)")


if __name__ == "__main__":
    main()

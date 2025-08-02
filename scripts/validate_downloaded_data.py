import json

from pydantic import ValidationError
from treq.models import MCPServer

from pathlib import Path

from tqdm import tqdm

DATA_DIR = Path(__file__).parents[1].joinpath("data")
DATA_DIR.mkdir(parents=True, exist_ok=True)

SERVERS_FILE = DATA_DIR.joinpath("servers.jsonl")
SERVERS_DETAILS_FILE = DATA_DIR.joinpath("servers_details.json")


def main() -> None:
    with open(SERVERS_DETAILS_FILE, "r") as f:
        servers_details = json.load(f)

    total_servers = len(servers_details)
    invalid_servers = 0

    for server_id, server in tqdm(
        servers_details.items(), desc="Validating servers_details", unit="server"
    ):
        try:
            MCPServer.model_validate(server)
        except ValidationError as e:
            invalid_servers += 1
            print(f"Error validating server {server_id}: {e}")

    print(f"🗂️ Validated {total_servers} servers")
    if invalid_servers > 0:
        print(f"✅ Valid servers: {total_servers - invalid_servers}")
        print(f"❌ Invalid servers: {invalid_servers}")


if __name__ == "__main__":
    main()

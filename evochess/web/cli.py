import argparse
from collections.abc import Sequence
from pathlib import Path

import uvicorn

from evochess.web.app import create_app


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Tela web para jogar contra o bot.")
    parser.add_argument(
        "--runs-dir", type=Path, default=Path("runs"), help="pasta das execuções do treino"
    )
    parser.add_argument("--host", default="127.0.0.1", help="endereço em que o servidor escuta")
    parser.add_argument("--port", type=int, default=8000, help="porta do servidor")
    args = parser.parse_args(argv)

    print(f"Jogue em http://{args.host}:{args.port}", flush=True)
    uvicorn.run(create_app(args.runs_dir), host=args.host, port=args.port, log_level="warning")

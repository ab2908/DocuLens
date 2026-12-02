"""python -m doculens.api [--host 127.0.0.1] [--port 8000]"""

import argparse

import uvicorn


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the DocuLens API.")
    parser.add_argument("--host", default="127.0.0.1", help="interface to bind (default: localhost only)")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    uvicorn.run("doculens.api.server:app", host=args.host, port=args.port)


if __name__ == "__main__":
    main()

"""CLI entry point for ``python -m tr_sindy_app.bridge``."""

from __future__ import annotations

import argparse

from .server import serve_stdio, serve_tcp


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="tr_sindy_app.bridge",
        description="Turbulence Realm SINDy JSON-RPC backend bridge.",
    )
    parser.add_argument(
        "--tcp",
        metavar="HOST:PORT",
        default=None,
        help="Serve over TCP instead of stdio (e.g. 127.0.0.1:18765).",
    )
    args = parser.parse_args(argv)
    if args.tcp:
        if ":" in args.tcp:
            host, port_s = args.tcp.rsplit(":", 1)
            port = int(port_s)
        else:
            host = "127.0.0.1"
            port = int(args.tcp)
        serve_tcp(host=host, port=port)
    else:
        serve_stdio()


if __name__ == "__main__":
    main()

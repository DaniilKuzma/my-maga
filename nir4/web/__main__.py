"""python -m nir4.web [--port 8000]: the local web interface on 127.0.0.1 (PLAN_NIR4.md, Задача 15)."""
from __future__ import annotations

import argparse
import sys


def main(argv=None):
    from nir4.web.app import HOST, PORT, create_app
    parser = argparse.ArgumentParser(description="Локальный веб-интерфейс комплекса; слушает только 127.0.0.1")
    parser.add_argument("--port", type=int, default=PORT, help=f"порт (по умолчанию {PORT})")
    args = parser.parse_args(argv)
    import uvicorn
    print(f"интерфейс: http://{HOST}:{args.port}/ (остановка — Ctrl+C)", flush=True)
    uvicorn.run(create_app(), host=HOST, port=args.port, log_level="warning")
    return 0


if __name__ == "__main__":
    sys.exit(main())

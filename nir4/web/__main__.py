"""python -m nir4.web [--port 8000] [--root DIR]: the local web interface on 127.0.0.1 (PLAN_NIR4.md, задачи 15–16)."""
from __future__ import annotations

import argparse
import sys


def main(argv=None):
    from nir4 import jobs
    from nir4.web.app import HOST, PORT, create_app
    parser = argparse.ArgumentParser(description="Локальный веб-интерфейс комплекса; слушает только 127.0.0.1")
    parser.add_argument("--port", type=int, default=PORT, help=f"порт (по умолчанию {PORT})")
    parser.add_argument("--root", default=None,
                        help="корень реестра задач и прогонов (по умолчанию — проект: outputs/nir4/); для проверок — "
                             "временный каталог, как у scripts/nir4.py --root")
    args = parser.parse_args(argv)
    import uvicorn
    queue = jobs.Queue(root=args.root) if args.root else None
    print(f"интерфейс: http://{HOST}:{args.port}/ (остановка — Ctrl+C)", flush=True)
    uvicorn.run(create_app(queue), host=HOST, port=args.port, log_level="warning")
    return 0


if __name__ == "__main__":
    sys.exit(main())

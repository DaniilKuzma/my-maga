"""python -m nir4.web [--port 8000] [--root DIR]: the local web interface on 127.0.0.1 (PLAN_NIR4.md, задачи 15–16)."""
from __future__ import annotations

import argparse
import sys


def main(argv=None):
    from nir4 import jobs
    from nir4.web.app import HOST, PORT, ServerLock, ServerLockError, create_app
    parser = argparse.ArgumentParser(description="Локальный веб-интерфейс комплекса; слушает только 127.0.0.1")
    parser.add_argument("--port", type=int, default=PORT, help=f"порт (по умолчанию {PORT})")
    parser.add_argument("--root", default=None,
                        help="корень реестра задач и прогонов (по умолчанию — проект: outputs/nir4/); для проверок — "
                             "временный каталог, как у scripts/nir4.py --root; второй сервер на том же корне не "
                             "запускается")
    args = parser.parse_args(argv)
    queue = jobs.Queue(root=args.root)
    try:  # one server per root (PLAN_REVIEW_FIXES.md, Задача 9): taken before the port, held while it runs
        lock = ServerLock(queue.root).acquire()
    except ServerLockError as error:
        print(error, file=sys.stderr, flush=True)
        return 1
    import uvicorn
    try:
        print(f"интерфейс: http://{HOST}:{args.port}/ (остановка — Ctrl+C)", flush=True)
        uvicorn.run(create_app(queue, lock=lock), host=HOST, port=args.port, log_level="warning")
    finally:
        lock.release()
    return 0


if __name__ == "__main__":
    sys.exit(main())

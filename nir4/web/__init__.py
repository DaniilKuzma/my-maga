"""The local web interface of the complex (PLAN_NIR4.md, block 5; research/NIR4.md §19).

FastAPI + Jinja2, pages built on the server; static files only from nir4/web/static (no external address: the
interface works without the internet). The server listens on 127.0.0.1 only. It computes nothing itself: jobs go
through the queue of nir4/jobs.py, which runs the same command line as a user.

  python -m nir4.web [--port 8000]
"""
from nir4.web.app import HOST, PORT, create_app

__all__ = ["HOST", "PORT", "create_app"]

"""API keys come from the environment or from a .env file, never from the code."""
import os

from nirob import settings


def key(name):
    if os.environ.get(name):
        return os.environ[name]
    path = os.path.join(settings.ROOT, ".env")
    if os.path.exists(path):
        for line in open(path):
            if line.startswith(name + "="):
                return line.split("=", 1)[1].strip()
    raise RuntimeError(f"{name} is not set (put a line {name}=... in the .env file)")

"""One server for the built screen and the API. Used by start.bat."""
from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

from reid.api import app as api

app = FastAPI(title="Re-ID Workbench")
app.mount("/api", api)  # the screen calls /api/..., as in development
app.mount("/", StaticFiles(directory="frontend/dist", html=True))

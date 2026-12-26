"""Run with:  uvicorn api:app --port 8000   (needs .env; see README.md)"""
from search101.api import create_app

app = create_app()

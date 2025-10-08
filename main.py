"""Run the RAG query preprocessing FastAPI app.

Usage:
	pip install -r requirements.txt
	python main.py

This will start uvicorn serving the `api.app` FastAPI application.
"""

from api import app


def run():
	import uvicorn

	uvicorn.run("api:app", host="0.0.0.0", port=8000, reload=True)


if __name__ == "__main__":
	run()

import httpx
from app.router.research_router import router
from contextlib import asynccontextmanager
from fastapi import FastAPI

@asynccontextmanager
async def lifespan(app: FastAPI):
    async with httpx.AsyncClient(
        timeout=httpx.Timeout(10.0, connect=4.0),
        limits=httpx.Limits(max_connections=100, max_keepalive_connections=20),
        follow_redirects=True,
        headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) Chrome/131.0.0.0"},
    ) as client:
        app.state.http_client = client
        yield

app = FastAPI(lifespan=lifespan)

app.include_router(router)

@app.get("/")
def health_check():
    return {
        "success": True,
        "message": "Multi-Agent System is running successfully"
    }
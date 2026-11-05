import time
import asyncio
from fastapi import FastAPI
import uvicorn

app = FastAPI()

# Anti-pattern: Blocking code inside async def
@app.get("/bad-async")
async def bad_async():
    time.sleep(3)  # Simulates your 3-second synchronous RAG invoke
    return {"message": "done"}

# Correct pattern for blocking code: plain def
@app.get("/good-sync")
def good_sync():
    time.sleep(3)  # Simulates your 3-second synchronous RAG invoke
    return {"message": "done"}

@app.get("/ping")
async def ping():
    return {"status": "pong"}

if __name__ == "__main__":
    uvicorn.run(app, port=8001)
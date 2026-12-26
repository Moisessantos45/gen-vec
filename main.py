import asyncio
import os
from contextlib import asynccontextmanager
from pathlib import Path
from fastapi import FastAPI
from pydantic import BaseModel
from fastembed import TextEmbedding

HOST = "127.0.0.1"
PORT = int(os.getenv("PORT", "8000"))

MODEL_DIR = str(
    Path(__file__).resolve().parent / "models" / "paraphrase-multilingual-MiniLM-L12-v2"
)

ml_models = {}

def load_model() -> TextEmbedding:
    return TextEmbedding(
        model_name="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
        specific_model_path=MODEL_DIR,
        local_files_only=True,
    )

@asynccontextmanager
async def lifespan(app: FastAPI):
    ml_models["embedder"] = await asyncio.to_thread(load_model)
    yield
    ml_models.clear()

app = FastAPI(lifespan=lifespan)

class EmbedRequest(BaseModel):
    text: str

@app.post("/embed")
def generate_embedding(req: EmbedRequest):
    vector = next(ml_models["embedder"].embed([req.text])).tolist()
    return {"embedding": vector}

if __name__ == "__main__":
    import uvicorn

    uvicorn.run("main:app", host=HOST, port=PORT)

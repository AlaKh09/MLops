import hashlib
import hmac
import os

from fastapi import FastAPI, Header, HTTPException, Request
from prefect.deployments import run_deployment

app = FastAPI()
SECRET = os.environ["GITHUB_WEBHOOK_SECRET"].encode()
BRANCH = "refs/heads/main"


@app.post("/webhook")
async def webhook(request: Request, x_hub_signature_256: str = Header(None)):
    body = await request.body()

    # 1. check the signature, so only GitHub can trigger us
    expected = "sha256=" + hmac.new(SECRET, body, hashlib.sha256).hexdigest()
    if not x_hub_signature_256 or not hmac.compare_digest(expected, x_hub_signature_256):
        raise HTTPException(status_code=401, detail="Bad signature")

    # 2. keep only pushes on the wanted branch
    payload = await request.json()
    if payload.get("ref") != BRANCH:
        return {"status": "ignored"}

    # 3. ask Prefect to start a run (timeout=0 = do not wait)
    await run_deployment(name="code/ml-pipeline-code", timeout=0)
    return {"status": "started"}

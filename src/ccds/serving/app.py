import base64
from io import BytesIO
from PIL import Image
import json
import os
import subprocess
import sys
import urllib.error
import urllib.request
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Query, Request, Response, HTTPException
from fastapi.responses import JSONResponse

from ccds.monitoring.drift import detect_drift, DEFAULT_DAYS


model_path = "models/model"
version_file = Path("artifacts/version.json")
inference_log_path = Path("artifacts/inference_log.json")
drift_baseline_stats_path = Path("artifacts/drift_baseline_stats.json")

upstream_port = 5002
upstream_host = "127.0.0.1"


def _start_scoring_server():
    env = os.environ.copy()

    interpreter_bin = os.path.dirname(os.path.abspath(sys.executable))
    env["PATH"] = os.pathsep.join(
        [interpreter_bin, env.get("PATH", "")]
    )

    proc = subprocess.Popen([
        sys.executable, "-m", "mlflow", "models", "serve",
        "-m", model_path,
        "-p", str(upstream_port),
        "--workers", "1",
        "--host", upstream_host,
        "--no-conda",
    ], env=env)

    return proc


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.scoring_proc = _start_scoring_server()

    try:
        yield
    finally:
        proc = app.state.scoring_proc
        if proc.poll() is None:
            proc.terminate()
            proc.wait(timeout=10)


app = FastAPI(lifespan=lifespan)


def _upstream_health():
    try:
        with urllib.request.urlopen(
            f"http://{upstream_host}:{upstream_port}/health",
            timeout=1.0,
        ) as resp:
            return resp.status

    except urllib.error.HTTPError as e:
        return e.code

    except (urllib.error.URLError, TimeoutError, OSError):
        return None


@app.get("/health")
def health():
    if app.state.scoring_proc.poll() is not None:
        return JSONResponse(
            content={"status": "error"},
            status_code=503,
        )

    if _upstream_health() == 200:
        return {"status": "ok"}

    return JSONResponse(
        content={"status": "loading"},
        status_code=503,
    )

def validate_images(body):
    try:
        payload = json.loads(body)
    except ValueError:
        raise HTTPException(status_code=400, detail="Invalid JSON")

    if not isinstance(payload, dict) or set(payload) != {"instances"}:
        raise HTTPException(status_code=400, detail="Expected instances")

    images = payload["instances"]

    if not isinstance(images, list) or not images:
        raise HTTPException(status_code=400, detail="Expected a list of images")

    for image in images:
        if not isinstance(image, str):
            raise HTTPException(status_code=400, detail="Invalid image")

        try:
            image_bytes = base64.b64decode(image, validate=True)
            with Image.open(BytesIO(image_bytes)) as img:
                img.verify()
        except (ValueError, OSError, SyntaxError, Image.DecompressionBombError):
            raise HTTPException(status_code=400, detail="Invalid image")

    return payload


@app.post("/invocations")
@app.post("/infer")
async def invocations(request: Request):
    body = bytearray()

    async for chunk in request.stream():
        body.extend(chunk)
        if len(body) > 10 * 1024 * 1024:
            raise HTTPException(
                status_code=413,
                detail="Request too large",
            )

    payload = validate_images(body)
    body = json.dumps(payload).encode()

    req = urllib.request.Request(
        f"http://{upstream_host}:{upstream_port}/invocations",
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    try:
        with urllib.request.urlopen(req, timeout=300) as resp:
            return Response(
                content=resp.read(),
                status_code=resp.status,
                media_type=resp.headers.get(
                    "content-type", "application/json"
                ),
            )

    except urllib.error.HTTPError as e:
        return Response(
            content=e.read(),
            status_code=e.code,
            media_type=e.headers.get(
                "content-type", "application/json"
            ),
        )

    except (urllib.error.URLError, TimeoutError, OSError) as e:
        return JSONResponse(
            content={"status": "error", "detail": str(e)},
            status_code=502,
        )
    

@app.get("/version")
def version():
    """Model version of the served model."""

    if version_file.exists():
        with open(version_file) as f:
            return json.load(f)

    return {"model_version": "unknown", "trained_at": None}


@app.get("/drift")
def drift(days: int = Query(default=DEFAULT_DAYS, ge=1)):
    """Run drift detection over logged predictions."""

    logs = []
    if inference_log_path.exists():
        with open(inference_log_path) as f:
            logs = json.load(f)

    if not drift_baseline_stats_path.exists():
        raise HTTPException(
            status_code=503,
            detail="Baseline statistics not available",
        )

    with open(drift_baseline_stats_path) as f:
        baseline = json.load(f)

    return detect_drift(logs, days=days, baseline_stats=baseline)
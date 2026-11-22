"""API de análise comportamental de roedores · Biotério Forte

Rodar:  python app.py            (ou: uvicorn app:app --host 0.0.0.0 --port 8000)
Abrir:  http://localhost:8000/demo/

Variáveis de ambiente (opcionais):
  MODEL_DIR        pasta do modelo (padrão: api/model, onde você extrai rodent_behavior_model.zip)
  JOBS_DIR         onde ficam as análises (padrão: api/jobs)
  MAX_UPLOAD_MB    tamanho máximo do arquivo (padrão: 1024)
  JOB_TTL_HOURS    apaga análises mais antigas que isso (padrão: 48)
  ALLOWED_ORIGINS  origens permitidas no CORS, separadas por vírgula ("*" libera todas)
  PORT             porta (padrão: 8000)
"""
from __future__ import annotations

import json
import os
import shutil
import threading
import time
import traceback
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles

from engine.pipeline import IMAGE_EXT, VIDEO_EXT, SPECIES, Models, Params, gpu_info, run_image, run_video

VERSION = "1.0.0"
HERE = Path(__file__).resolve().parent
SITE_DIR = HERE.parent
MODEL_DIR = Path(os.environ.get("MODEL_DIR", HERE / "model"))
JOBS_DIR = Path(os.environ.get("JOBS_DIR", HERE / "jobs"))
MAX_UPLOAD = int(float(os.environ.get("MAX_UPLOAD_MB", "1024")) * 1024 * 1024)
JOB_TTL = float(os.environ.get("JOB_TTL_HOURS", "48")) * 3600
ORIGINS = [o.strip() for o in os.environ.get(
    "ALLOWED_ORIGINS",
    "https://bioterioforte.com.br,https://www.bioterioforte.com.br,http://localhost:8000,http://127.0.0.1:8000,"
    "http://localhost:5500,http://127.0.0.1:5500,null").split(",") if o.strip()]

JOBS_DIR.mkdir(parents=True, exist_ok=True)
models = Models(MODEL_DIR)
executor = ThreadPoolExecutor(max_workers=1)       # uma análise por vez na GPU; as outras esperam na fila
jobs: dict[str, dict] = {}
jobs_lock = threading.Lock()
STAGES = ["na fila", "preparando", "segmentando", "pontos do corpo", "comportamentos", "quantificando",
          "gerando vídeo", "concluído"]

app = FastAPI(title="Biotério Forte · Análise de roedores", version=VERSION,
              description="Segmentação, partes do corpo, comportamento social (MABe) e quantificação.")
app.add_middleware(CORSMiddleware, allow_origins=["*"] if "*" in ORIGINS else ORIGINS,
                   allow_methods=["*"], allow_headers=["*"])


@app.middleware("http")
async def private_network(request: Request, call_next):
    # Permite que a página publicada (https) chame a API rodando no computador local (Chrome: Private Network Access)
    response = await call_next(request)
    if request.headers.get("access-control-request-private-network"):
        response.headers["Access-Control-Allow-Private-Network"] = "true"
    return response


# ------------------------------------------------------------------ jobs
def _job_dir(job_id: str) -> Path:
    if not job_id.isalnum():
        raise HTTPException(404, "Análise não encontrada")
    return JOBS_DIR / job_id


def _save(job):
    d = _job_dir(job["id"])
    d.mkdir(parents=True, exist_ok=True)
    tmp = d / "job.json.tmp"
    tmp.write_text(json.dumps({k: v for k, v in job.items() if k != "result"}, ensure_ascii=False))
    tmp.replace(d / "job.json")


def _update(job_id, **kw):
    with jobs_lock:
        job = jobs[job_id]
        job.update(kw)
        job["updated"] = time.time()
        _save(job)


def _public(job, with_result=True):
    out = {k: v for k, v in job.items() if k not in ("input_path", "result")}
    out["queue_position"] = _queue_position(job["id"]) if job["status"] == "queued" else 0
    if with_result and job["status"] == "done":
        res = job.get("result")
        if res is None:
            p = _job_dir(job["id"]) / "resultado.json"
            res = json.loads(p.read_text()) if p.exists() else None
        if res is not None:
            res = dict(res)
            res["files"] = {k: f"/api/jobs/{job['id']}/files/{v}" for k, v in (res.get("files") or {}).items()}
        out["result"] = res
    return out


def _queue_position(job_id):
    queued = sorted((j for j in jobs.values() if j["status"] == "queued"), key=lambda j: j["created"])
    for i, j in enumerate(queued, start=1):
        if j["id"] == job_id:
            return i
    return 0


def _run(job_id):
    job = jobs[job_id]
    t0 = time.time()
    _update(job_id, status="running", stage="preparando", progress=0.01, started=t0)

    def progress(stage, frac, msg=""):
        _update(job_id, stage=stage, progress=round(float(frac), 4), message=msg)

    try:
        params = Params(**job["params"])
        fn = run_video if job["kind"] == "video" else run_image
        result = fn(models, job["input_path"], _job_dir(job_id), params, progress)
        with jobs_lock:
            jobs[job_id]["result"] = result
        _update(job_id, status="done", stage="concluído", progress=1.0, message="Análise concluída",
                elapsed_s=round(time.time() - t0, 1))
    except Exception as e:
        traceback.print_exc()
        _update(job_id, status="error", message=str(e) or type(e).__name__, elapsed_s=round(time.time() - t0, 1))
    finally:
        if job.get("delete_input", True):
            try:
                Path(job["input_path"]).unlink(missing_ok=True)
            except Exception:
                pass


def _cleanup():
    now = time.time()
    for d in JOBS_DIR.iterdir():
        try:
            if d.is_dir() and now - d.stat().st_mtime > JOB_TTL:
                with jobs_lock:
                    if jobs.get(d.name, {}).get("status") in ("queued", "running"):
                        continue
                    jobs.pop(d.name, None)
                shutil.rmtree(d, ignore_errors=True)
        except Exception:
            pass


def _load_existing():
    for f in JOBS_DIR.glob("*/job.json"):
        try:
            j = json.loads(f.read_text())
            if j.get("status") in ("queued", "running"):
                j.update(status="error", message="A API foi reiniciada durante a análise. Envie o arquivo de novo.")
            jobs[j["id"]] = j
        except Exception:
            pass


_load_existing()
_cleanup()


# ------------------------------------------------------------------ rotas
@app.get("/api/health")
def health():
    return {
        "status": "ok",
        "version": VERSION,
        "model": models.info(),
        "gpu": gpu_info(),
        "queue": sum(1 for j in jobs.values() if j["status"] in ("queued", "running")),
        "limits": {"max_upload_mb": MAX_UPLOAD // (1024 * 1024)},
        "species": {k: v["label"] for k, v in SPECIES.items()},
        "accept": {"image": sorted(IMAGE_EXT), "video": sorted(VIDEO_EXT)},
    }


def _opt_float(v: Optional[str]):
    if v is None or str(v).strip() in ("", "null", "undefined", "auto"):
        return None
    x = float(str(v).replace(",", "."))
    if x <= 0:
        raise HTTPException(422, "Valores numéricos precisam ser maiores que zero")
    return x


@app.post("/api/analyze")
async def analyze(
    file: UploadFile = File(...),
    n_animals: int = Form(2),
    species: str = Form("mouse"),
    pix_per_cm: Optional[str] = Form(None),
    thermal_to_gray: bool = Form(True),
    conf: float = Form(0.35),
    max_seconds: Optional[str] = Form(None),
    render: bool = Form(True),
    immobile_cm_s: Optional[str] = Form(None),
    contact_cm: Optional[str] = Form(None),
):
    if not models.available():
        raise HTTPException(503, f"Modelo não encontrado em {models.dir}. Extraia rodent_behavior_model.zip em api/model.")
    name = Path(file.filename or "arquivo").name
    ext = Path(name).suffix.lower()
    kind = "video" if ext in VIDEO_EXT else "image" if ext in IMAGE_EXT else None
    if kind is None:
        raise HTTPException(415, f"Formato {ext or '?'} não suportado. Use imagem ({', '.join(sorted(IMAGE_EXT))}) "
                                 f"ou vídeo ({', '.join(sorted(VIDEO_EXT))}).")
    if species not in SPECIES:
        raise HTTPException(422, f"Espécie inválida: {species}")
    if not 1 <= n_animals <= 6:
        raise HTTPException(422, "Número de animais deve estar entre 1 e 6")
    if not 0.01 <= conf <= 0.99:
        raise HTTPException(422, "Confiança deve estar entre 0,01 e 0,99")

    _cleanup()
    job_id = uuid.uuid4().hex[:16]
    d = _job_dir(job_id)
    d.mkdir(parents=True)
    dest = d / f"entrada{ext}"
    size = 0
    with open(dest, "wb") as fh:
        while chunk := await file.read(4 * 1024 * 1024):
            size += len(chunk)
            if size > MAX_UPLOAD:
                fh.close()
                shutil.rmtree(d, ignore_errors=True)
                raise HTTPException(413, f"Arquivo maior que {MAX_UPLOAD // (1024 * 1024)} MB")
            fh.write(chunk)
    if size == 0:
        shutil.rmtree(d, ignore_errors=True)
        raise HTTPException(422, "Arquivo vazio")

    params = Params(n_animals=n_animals, species=species, pix_per_cm=_opt_float(pix_per_cm),
                    thermal_to_gray=thermal_to_gray, conf=conf, max_seconds=_opt_float(max_seconds), render=render,
                    immobile_cm_s=_opt_float(immobile_cm_s), contact_cm=_opt_float(contact_cm))
    job = {"id": job_id, "kind": kind, "filename": name, "size_bytes": size, "status": "queued", "stage": "na fila",
           "progress": 0.0, "message": "Aguardando na fila", "created": time.time(), "updated": time.time(),
           "params": asdict(params), "input_path": str(dest)}
    with jobs_lock:
        jobs[job_id] = job
        _save(job)
    executor.submit(_run, job_id)
    return _public(job, with_result=False)


@app.get("/api/jobs")
def list_jobs(limit: int = 20):
    items = sorted(jobs.values(), key=lambda j: -j["created"])[:limit]
    return [_public(j, with_result=False) for j in items]


@app.get("/api/jobs/{job_id}")
def get_job(job_id: str):
    job = jobs.get(job_id)
    if not job:
        raise HTTPException(404, "Análise não encontrada (pode ter expirado)")
    return _public(job)


@app.get("/api/jobs/{job_id}/files/{name}")
def get_file(job_id: str, name: str, download: bool = False):
    if Path(name).name != name or name.startswith(("entrada", "job.json")):
        raise HTTPException(404, "Arquivo não encontrado")
    p = _job_dir(job_id) / name
    if not p.is_file():
        raise HTTPException(404, "Arquivo não encontrado")
    base = Path(jobs.get(job_id, {}).get("filename", "analise")).stem
    fname = f"{base}_{name}" if download else None
    return FileResponse(p, filename=fname)


@app.delete("/api/jobs/{job_id}")
def delete_job(job_id: str):
    job = jobs.get(job_id)
    if not job:
        raise HTTPException(404, "Análise não encontrada")
    if job["status"] in ("queued", "running"):
        raise HTTPException(409, "A análise ainda está em andamento")
    with jobs_lock:
        jobs.pop(job_id, None)
    shutil.rmtree(_job_dir(job_id), ignore_errors=True)
    return {"deleted": job_id}


# ------------------------------------------------------------------ site (para abrir a demo em http://localhost:8000/demo/)
@app.get("/", include_in_schema=False)
def root():
    return RedirectResponse("/demo/")


class SiteFiles(StaticFiles):
    """Serve o site, mas nunca a pasta da API (modelo, uploads) nem pastas ocultas (.git)."""

    async def get_response(self, path, scope):
        first = path.replace("\\", "/").lstrip("/").split("/")[0].lower()
        if first == "api" or first.startswith("."):
            raise HTTPException(404, "Não encontrado")
        return await super().get_response(path, scope)


if (SITE_DIR / "demo" / "index.html").exists():
    app.mount("/", SiteFiles(directory=SITE_DIR, html=True), name="site")


if __name__ == "__main__":
    import uvicorn
    port = int(os.environ.get("PORT", "8000"))
    print(f"\n  Biotério Forte · API de análise\n  Modelo: {models.dir}  ({'ok' if models.available() else 'NÃO ENCONTRADO'})"
          f"\n  GPU: {gpu_info()['name'] or 'não (CPU)'}\n  Abra: http://localhost:{port}/demo/\n")
    uvicorn.run(app, host=os.environ.get("HOST", "0.0.0.0"), port=port)

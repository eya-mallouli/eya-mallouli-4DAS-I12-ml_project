import hashlib
import hmac
import os

import httpx
from fastapi import FastAPI, Header, HTTPException, Request

app = FastAPI()

# Secret partagé avec GitHub : lu dans une variable d'environnement, jamais dans le code
SECRET = os.environ.get("GITHUB_WEBHOOK_SECRET", "")
# Adresse de l'API du serveur Prefect
PREFECT_API_URL = os.environ.get("PREFECT_API_URL", "http://127.0.0.1:4200/api")
# On ne réagit qu'aux push sur la branche main
BRANCHE = "refs/heads/main"
# Déploiement lancé à chaque push (format flow/déploiement)
DEPLOIEMENT = "code/ml-pipeline-code"


def signature_valide(corps: bytes, signature: str | None) -> bool:
    """Vérifie la signature HMAC-SHA256 envoyée par GitHub."""
    if not SECRET or not signature:
        return False
    attendue = "sha256=" + hmac.new(SECRET.encode(), corps, hashlib.sha256).hexdigest()
    return hmac.compare_digest(attendue, signature)  # comparaison à temps constant


async def lancer_deploiement(nom: str) -> str:
    """Demande à l'API Prefect de créer un Flow Run pour le déploiement."""
    flow_name, deployment_name = nom.split("/")
    async with httpx.AsyncClient(base_url=PREFECT_API_URL, timeout=10) as client:
        dep = await client.get(f"/deployments/name/{flow_name}/{deployment_name}")
        dep.raise_for_status()
        run = await client.post(
            f"/deployments/{dep.json()['id']}/create_flow_run", json={}
        )
        run.raise_for_status()
        return run.json()["id"]


@app.post("/webhook")
async def webhook(
    request: Request,
    x_hub_signature_256: str | None = Header(default=None),
    x_github_event: str | None = Header(default=None),
):
    corps = await request.body()
    if not signature_valide(corps, x_hub_signature_256):
        raise HTTPException(status_code=401, detail="Signature invalide")
    if x_github_event == "ping":  # message de test envoyé par GitHub
        return {"status": "pong"}
    if x_github_event != "push":
        return {"status": "ignoré", "raison": "événement non géré"}
    payload = await request.json()
    if payload.get("ref") != BRANCHE:
        return {"status": "ignoré", "raison": "autre branche"}
    run_id = await lancer_deploiement(DEPLOIEMENT)
    return {"status": "lancé", "flow_run_id": run_id}

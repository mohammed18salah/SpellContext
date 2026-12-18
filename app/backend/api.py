"""Local HTTP bindings for inference and read-only research evidence."""

from fastapi import APIRouter, Request
from fastapi.responses import Response

from .schemas import Comparison, ContextRequest, Correction, EditRequest, Explanation, Models, TextRequest, Tokens, WordRequest
from .services.evidence import EvidenceCase, Experiments, Figure, Metrics
from .services.inference import ArtifactsError, edit_explanation, tokenize

router = APIRouter(prefix="/api")


def models(request):
    if request.app.state.inference is None:
        raise ArtifactsError(request.app.state.model_error)
    return request.app.state.inference


def evidence(request):
    if request.app.state.evidence is None:
        raise ArtifactsError(request.app.state.evidence_error)
    return request.app.state.evidence


@router.get("/models", response_model=Models, tags=["Inference"])
def get_models(request: Request):
    return models(request).models


@router.post("/tokenize", response_model=Tokens, tags=["Inference"])
def select_tokens(payload: TextRequest, request: Request):
    tokens = tokenize(payload.text)
    inference = request.app.state.inference
    if inference is None:
        return Tokens(tokens=tokens)
    return Tokens(
        tokens=tokens,
        unknown_indices=[token.index for token in tokens if token.normalized not in inference.generator.vocabulary],
    )


@router.post("/correct/word", response_model=Correction, tags=["Inference"])
def correct_word(payload: WordRequest, request: Request):
    return models(request).correct(payload)


@router.post("/correct/context", response_model=Correction, tags=["Inference"])
def correct_context(payload: ContextRequest, request: Request):
    return models(request).correct(payload)


@router.post("/compare", response_model=Correction, tags=["Inference"])
def compare(payload: Comparison, request: Request):
    return models(request).correct(payload, compare=True)


@router.post("/candidates", response_model=Correction, tags=["Inference"])
def candidates(payload: Comparison, request: Request):
    return models(request).correct(payload, compare=True)


@router.post("/explain", response_model=Explanation, tags=["Algorithm"])
def explain(payload: EditRequest):
    return edit_explanation(payload.source, payload.target)


@router.get("/research/metrics", response_model=Metrics, tags=["Research"])
def metrics(request: Request):
    return evidence(request).metrics


@router.get("/research/experiments", response_model=Experiments, tags=["Research"])
def experiments(request: Request):
    return evidence(request).experiments


@router.get("/research/errors", response_model=list[EvidenceCase], tags=["Research"])
def errors(request: Request):
    return evidence(request).errors


@router.get("/research/figures", response_model=list[Figure], tags=["Research"])
def figures(request: Request):
    return evidence(request).figures


@router.get("/research/figures/{asset}", tags=["Research"])
def figure(asset: str, request: Request):
    item = evidence(request).assets.get(asset)
    if item is None:
        from fastapi import HTTPException

        raise HTTPException(status_code=404, detail="The requested archived figure was not found.")
    body, media_type = item
    return Response(body, media_type=media_type, headers={"X-Content-Type-Options": "nosniff"})

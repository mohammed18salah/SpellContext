"""Entry point for the localhost SpellContext application."""

from contextlib import asynccontextmanager
import logging

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.openapi.docs import get_swagger_ui_html
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from starlette.middleware.trustedhost import TrustedHostMiddleware
from starlette.staticfiles import StaticFiles

from .api import router
from .config import MAX_BODY_BYTES, Settings
from .schemas import ErrorResponse, Failure, Health
from .services.evidence import load_evidence, load_public_evidence
from .services.inference import ArtifactsError, Inference, InputError, ServiceBusy

logger = logging.getLogger(__name__)


def failure(status, code, message, fields=None):
    result = ErrorResponse(error=Failure(code=code, message=message, fields=fields or []))
    return JSONResponse(status_code=status, content=result.model_dump())


class RequestSizeLimit:
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope["method"] != "POST" or not scope["path"].startswith("/api/"):
            await self.app(scope, receive, send)
            return
        body = bytearray()
        while True:
            message = await receive()
            if message["type"] == "http.disconnect":
                return
            chunk = message.get("body", b"")
            if len(body) + len(chunk) > MAX_BODY_BYTES:
                response = failure(413, "request_too_large", f"Send at most {MAX_BODY_BYTES:,} bytes per request.")
                await response(scope, receive, send)
                return
            body.extend(chunk)
            if not message.get("more_body", False):
                break
        consumed = False

        async def replay():
            nonlocal consumed
            if consumed:
                return await receive()
            consumed = True
            return {"type": "http.request", "body": bytes(body), "more_body": False}

        await self.app(scope, replay, send)


def create_app(
    settings: Settings | None = None,
    *,
    trusted_hosts: tuple[str, ...] | None = ("127.0.0.1", "localhost"),
    serve_frontend: bool = True,
):
    settings = settings or Settings.from_environment()

    @asynccontextmanager
    async def lifespan(app):
        archive = settings.root / "evidence/experiments/phase8/archives/SpellContext_Phase8_Resume.zip"
        evidence = load_evidence if settings.model_mode == "frozen" and archive.exists() else load_public_evidence
        for field, factory in (("inference", lambda root: Inference(root, settings.model_mode)), ("evidence", evidence)):
            error_field = "model_error" if field == "inference" else "evidence_error"
            try:
                setattr(app.state, field, factory(settings.root))
                setattr(app.state, error_field, None)
            except (ArtifactsError, OSError, KeyError, ValueError, StopIteration) as error:
                logger.exception("Could not initialize %s", field)
                setattr(app.state, field, None)
                setattr(app.state, error_field, str(error) if isinstance(error, ArtifactsError) else
                        f"The local {field} files are invalid. Restore the verified project artifacts.")
        yield

    app = FastAPI(title="SpellContext Local API", version="1.0", lifespan=lifespan, docs_url=None, redoc_url=None)
    app.add_middleware(RequestSizeLimit)
    app.add_middleware(CORSMiddleware, allow_origins=settings.origins, allow_methods=["GET", "POST"],
                       allow_headers=["Content-Type"])
    if trusted_hosts is not None:
        app.add_middleware(TrustedHostMiddleware, allowed_hosts=list(trusted_hosts))
    app.include_router(router)

    @app.get("/api/health", response_model=Health, tags=["Status"])
    def health(request: Request):
        state = request.app.state
        errors = [error for error in (state.model_error, state.evidence_error) if error]
        sample = Health(status="unavailable" if errors else "ready", models_ready=state.inference is not None,
                        evidence_ready=state.evidence is not None, message=" ".join(errors) or None)
        body = sample.model_dump(exclude={"model_mode"})
        if settings.model_mode != "frozen":
            body["model_mode"] = settings.model_mode
        return JSONResponse(status_code=503 if errors else 200, content=body)

    @app.exception_handler(RequestValidationError)
    async def invalid_payload(request: Request, error: RequestValidationError):
        fields = [{"field": ".".join(map(str, record["loc"])), "message": record["msg"]} for record in error.errors()]
        return failure(422, "invalid_input", "Check the requested text and token position.", fields)

    @app.exception_handler(InputError)
    async def invalid_input(request: Request, error: InputError):
        return failure(422, "invalid_input", str(error))

    @app.exception_handler(ArtifactsError)
    async def unavailable(request: Request, error: ArtifactsError):
        return failure(503, "artifacts_unavailable", str(error))

    @app.exception_handler(ServiceBusy)
    async def busy(request: Request, error: ServiceBusy):
        return failure(429, "model_busy", str(error))

    from starlette.exceptions import HTTPException as StarletteHTTPException

    @app.exception_handler(StarletteHTTPException)
    async def http_error(request: Request, error: HTTPException):
        return failure(error.status_code, "http_error", str(error.detail))

    build = settings.root / "app/frontend/dist"
    swagger = build / "api-docs-assets"
    if not (swagger / "swagger-ui-bundle.js").is_file():
        swagger = settings.root / "app/frontend/node_modules/swagger-ui-dist"
    swagger_available = not serve_frontend or (swagger / "swagger-ui-bundle.js").is_file()
    if serve_frontend and swagger_available:
        app.mount("/api-docs-assets", StaticFiles(directory=swagger), name="offline-api-docs")

    @app.get("/docs", include_in_schema=False)
    def docs():
        if swagger_available:
            return get_swagger_ui_html(openapi_url="/openapi.json", title="SpellContext API documentation",
                swagger_js_url="/api-docs-assets/swagger-ui-bundle.js", swagger_css_url="/api-docs-assets/swagger-ui.css",
                swagger_favicon_url="/api-docs-assets/favicon-32x32.png", swagger_ui_parameters={"validatorUrl": None})
        return HTMLResponse('<h1>SpellContext Local API</h1><p><a href="/openapi.json">OpenAPI schema</a></p>')

    if serve_frontend and (build / "index.html").is_file():
        app.mount("/assets", StaticFiles(directory=build / "assets"), name="frontend-assets")

        @app.get("/", include_in_schema=False)
        def frontend():
            return FileResponse(build / "index.html")

    return app


app = create_app()

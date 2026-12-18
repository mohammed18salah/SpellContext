from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field

from .config import MAX_TEXT, MAX_TOKENS

ModelId = Literal["M0", "M1", "M2"]


class Contract(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class WordRequest(Contract):
    word: str = Field(min_length=1, max_length=128)


class TextRequest(Contract):
    text: str = Field(min_length=1, max_length=MAX_TEXT)


class ContextRequest(TextRequest):
    position: int = Field(ge=0, lt=MAX_TOKENS)


class WordComparison(WordRequest):
    mode: Literal["word"]


class ContextComparison(ContextRequest):
    mode: Literal["context"]


Comparison = Annotated[WordComparison | ContextComparison, Field(discriminator="mode")]


class EditRequest(Contract):
    source: str = Field(max_length=24)
    target: str = Field(max_length=24)


class Token(Contract):
    index: int
    text: str
    normalized: str
    start: int
    end: int
    sentence: int


class Tokens(Contract):
    tokens: list[Token]
    unknown_indices: list[int] | None = None


class Score(Contract):
    rank: int
    log_score: float | None
    log_error_likelihood: float | None = None
    left_log_probability: float | None = None
    right_log_probability: float | None = None
    weighted_context: float | None = None


class CandidateRow(Contract):
    word: str
    edit_distance: int
    log_prior: float
    unigram_probability: float
    error_likelihood: float | None
    scores: dict[ModelId, Score]


class Correction(Contract):
    mode: Literal["word", "context"]
    original_input: str
    observed: str
    observed_in_vocabulary: bool
    selected_token: Token | None
    left_context: str | None
    right_context: str | None
    candidate_count: int
    candidates: list[CandidateRow]
    top3: dict[ModelId, list[str]]
    status: Literal["ok", "no_candidates", "no_finite_suggestions"]
    duration_ms: float
    lexical_cache_hit: bool


class EditStep(Contract):
    operation: str
    position: int
    removed: str
    inserted: str
    before: str
    after: str


class Explanation(Contract):
    source: str
    target: str
    distance: int
    matrix: list[list[int]]
    steps: list[EditStep] | None


class Health(Contract):
    model_mode: Literal["demo", "frozen", "reconstructed"] | None = None
    status: Literal["ready", "unavailable"]
    models_ready: bool
    evidence_ready: bool
    message: str | None = None


class Failure(Contract):
    code: str
    message: str
    fields: list[dict[str, str]] = Field(default_factory=list)


class ErrorResponse(Contract):
    error: Failure


class ModelInfo(Contract):
    id: ModelId
    name: str
    artifact_sha256: str


class Models(Contract):
    mode: Literal['demo', 'frozen', 'reconstructed']
    models: list[ModelInfo]
    vocabulary_size: int
    max_distance: int
    include_original: bool
    alpha: float
    context_weight: float
    startup_ms: float


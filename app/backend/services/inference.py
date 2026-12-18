"""Adapt the frozen inference interfaces to local application requests."""

from bisect import bisect_right
from collections import OrderedDict
from dataclasses import asdict
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
from threading import BoundedSemaphore, Lock
from time import perf_counter
import unicodedata

from spellcontext.bigram_model import END, START, BigramLanguageModel
from spellcontext.candidate_generator import CandidateGenerator, normalize_candidate_token
from spellcontext.contextual_corrector import ContextualCorrector
from spellcontext.data_sources import sha256_file
from spellcontext.datasets import ASCII_WORD, SENTENCE_END, TOKEN_RUN
from spellcontext.edit_alignment import shortest_edit_script
from spellcontext.edit_distance import distance_matrix
from spellcontext.model_artifact import load_model_artifact
from spellcontext.noisy_channel import NoisyChannelCorrector
from spellcontext.phase7_tuning import json_bytes

from ..config import MAX_TOKENS, MAX_WORD
from ..schemas import CandidateRow, ContextRequest, Correction, Explanation, ModelInfo, Models, Score, Token, WordRequest

FREEZE_SHA256 = "2cab570f53cf02ee759225a232cabbb16f4ce9c618226e2dd7f45b2fc1c8238c"


class InputError(ValueError):
    pass


class ArtifactsError(RuntimeError):
    pass


class ServiceBusy(RuntimeError):
    pass


def verified_bytes(path: Path, expected: str) -> bytes:
    try:
        content = path.read_bytes()
    except OSError as error:
        raise ArtifactsError(f"Required file is unavailable: {path.name}") from error
    if sha256(content).hexdigest() != expected:
        raise ArtifactsError(f"SHA-256 verification failed: {path.name}")
    return content


def _utf16_offsets(text: str) -> list[int]:
    offsets = [0]
    for char in text:
        offsets.append(offsets[-1] + (2 if ord(char) > 0xFFFF else 1))
    return offsets


def tokenize(text: str) -> list[Token]:
    """Return canonical ASCII token runs with original UTF-16 spans and sentence indices."""
    offsets = _utf16_offsets(text)
    tokens = []
    start = 0
    ends = [match.end() for match in SENTENCE_END.finditer(text)] + [len(text)]
    for sentence, end in enumerate(ends):
        segment = text[start:end]
        canonical = unicodedata.normalize("NFC", segment.lower())
        boundaries = None
        if not segment.isascii():
            boundaries = [len(unicodedata.normalize("NFC", segment[:i].lower())) for i in range(len(segment) + 1)]
        for match in TOKEN_RUN.finditer(canonical):
            normalized = match.group()
            if not ASCII_WORD.fullmatch(normalized):
                continue
            a, b = match.span()
            if boundaries is not None:
                a, b = (bisect_right(boundaries, index) - 1 for index in (a, b))
            a, b = a + start, b + start
            tokens.append(Token(index=len(tokens), text=text[a:b], normalized=normalized,
                                start=offsets[a], end=offsets[b], sentence=sentence))
            if len(tokens) > MAX_TOKENS:
                raise InputError(f"Use at most {MAX_TOKENS} selectable English tokens.")
        start = end
    return tokens


def normalized_word(value: str, *, allow_empty: bool = False) -> str:
    try:
        word = normalize_candidate_token(value, allow_empty=allow_empty)
    except (ValueError, TypeError) as error:
        raise InputError("Enter a single word containing only English letters A–Z.") from error
    if len(word) > MAX_WORD:
        raise InputError(f"Use a selected word of at most {MAX_WORD} letters.")
    return word


def edit_explanation(source: str, target: str) -> Explanation:
    source = normalized_word(source, allow_empty=True)
    target = normalized_word(target, allow_empty=True)
    matrix = distance_matrix(source, target)
    script = shortest_edit_script(source, target)
    steps = []
    current = source
    for edit in script or ():
        changed = edit.apply(current)
        steps.append({**asdict(edit), "before": current, "after": changed})
        current = changed
    return Explanation.model_validate({"source": source, "target": target, "matrix": matrix,
                                       "distance": matrix[-1][-1], "steps": steps if script is not None else None})


def _finite(value: float | None) -> float | None:
    return value if value is not None and isfinite(value) else None


class Inference:
    def __init__(self, root: Path, mode: str = "frozen"):
        start = perf_counter()
        if mode == "demo":
            prior, channel, bigram, freeze = self._demo_models()
        elif mode == "reconstructed":
            prior, channel, bigram, freeze = self._reconstructed_models(root)
        else:
            prior, channel, bigram, freeze = self._frozen_models(root)
        self.generator = CandidateGenerator(prior.vocabulary, max_distance=freeze["max_distance"])
        self.channel = NoisyChannelCorrector(self.generator, prior, channel, include_original=freeze["include_original"])
        self.context = ContextualCorrector(self.channel, bigram, context_weight=freeze["lambda"])
        self.weight = freeze["lambda"]
        self.models = Models(models=[ModelInfo(id="M0", name="Unigram frequency", artifact_sha256=freeze["m1_sha256"]),
                                    ModelInfo(id="M1", name="Noisy channel", artifact_sha256=freeze["m1_sha256"]),
                                    ModelInfo(id="M2", name="Bigram context", artifact_sha256=freeze["bigram_sha256"])],
                             mode=mode, vocabulary_size=len(prior.vocabulary), max_distance=freeze["max_distance"],
                             include_original=freeze["include_original"], alpha=bigram.alpha,
                             context_weight=self.weight, startup_ms=(perf_counter()-start)*1000)
        self.cache = OrderedDict()
        self.cache_lock = Lock()
        self.workers = BoundedSemaphore(2)


    @staticmethod
    def _demo_models():
        from spellcontext.demo_fixture import ERRORS, SENTENCES
        from spellcontext.error_model import ErrorModel
        from spellcontext.unigram_model import UnigramLanguageModel

        sentences = [s.split() for s in SENTENCES]
        prior = UnigramLanguageModel.fit(w for s in sentences for w in s)
        channel = ErrorModel.fit(ERRORS)
        bigram = BigramLanguageModel.fit(sentences, prior.vocabulary, alpha=.1)
        return prior, channel, bigram, {
            "max_distance": 2, "include_original": False, "lambda": 1.0,
            "m1_sha256": sha256(json_bytes([prior.to_dict(), channel.to_dict()])).hexdigest(),
            "bigram_sha256": sha256(json_bytes(bigram.to_dict())).hexdigest(),
        }

    @staticmethod
    def _reconstructed_models(root):
        location = root / "artifacts/models/reconstructed"
        stamp = json.loads((location / "checksums.json").read_bytes())
        m1_path = location / "noisy_channel.json"
        verified_bytes(m1_path, stamp["m1_sha256"])
        prior, channel, _ = load_model_artifact(m1_path)
        raw = verified_bytes(location / "bigram.json", stamp["bigram_sha256"])
        bigram = BigramLanguageModel.from_dict(json.loads(raw))
        if bigram.vocabulary != prior.vocabulary:
            raise ArtifactsError("Reconstructed model vocabularies differ.")
        return prior, channel, bigram, {**stamp, "max_distance": 2, "include_original": False, "lambda": 1.0}

    @staticmethod
    def _frozen_models(root):
        freeze = json.loads(verified_bytes(root / "kaggle/ready/phase8/evaluation_checksums.json", FREEZE_SHA256))
        m1_path = root / "artifacts/models/phase5/noisy_channel.json"
        verified_bytes(m1_path, freeze["m1_sha256"])
        prior, channel, _ = load_model_artifact(m1_path)
        if sha256_file(m1_path) != freeze["m1_sha256"]:
            raise ArtifactsError("The noisy-channel artifact changed during startup.")
        envelope = json.loads(verified_bytes(root / "artifacts/models/phase7/bigram_v1.json", freeze["bigram_sha256"]))
        payload = envelope["payload"]
        if (envelope["kind"] != "spellcontext.bigram" or envelope["schema_version"] != 1
                or envelope["run_key"] != freeze["origins"]["phase7_run_key"]
                or envelope["payload_sha256"] != sha256(json_bytes(payload)).hexdigest()
                or payload["alpha"] != freeze["alpha"] or len(prior.vocabulary) != freeze["vocabulary_size"]
                or asdict(channel.config) != freeze["error_parameters"]):
            raise ArtifactsError("The model bundle differs from the frozen configuration.")
        return prior, channel, BigramLanguageModel.from_dict(payload), freeze

    def _lexical_rankings(self, observed):
        with self.cache_lock:
            cached = self.cache.get(observed)
            if cached is not None:
                self.cache.move_to_end(observed)
                return cached, True
        pool = self.generator.generate(observed, include_original=False)
        rankings = {model: tuple(self.channel.rank_candidates(observed, pool, mode=model)) for model in ("M0", "M1")}
        # Retain bounded, immutable lists. Large pools are still fully scored and returned.
        if len(pool) <= 512:
            with self.cache_lock:
                self.cache[observed] = rankings
                self.cache.move_to_end(observed)
                if len(self.cache) > 32:
                    self.cache.popitem(last=False)
        return rankings, False

    def correct(self, request: WordRequest | ContextRequest, *, compare: bool = False) -> Correction:
        if not self.workers.acquire(blocking=False):
            raise ServiceBusy("The local model is processing two requests. Try again in a moment.")
        try:
            return self._correct(request, compare)
        finally:
            self.workers.release()

    def _correct(self, request, compare):
        start = perf_counter()
        selected = left = right = None
        if isinstance(request, ContextRequest):
            original = request.text
            tokens = tokenize(original)
            if request.position >= len(tokens):
                raise InputError("Select an available English token in the current text.")
            i = request.position
            selected = tokens[i]
            observed = normalized_word(selected.normalized)
            left = tokens[i-1].normalized if i > 0 and tokens[i-1].sentence == selected.sentence else START
            right = tokens[i+1].normalized if i+1 < len(tokens) and tokens[i+1].sentence == selected.sentence else END
            modes = ("M0", "M1", "M2") if compare else ("M1", "M2")
        else:
            original = request.word
            observed = normalized_word(original)
            modes = ("M0", "M1")
        lexical, hit = self._lexical_rankings(observed)
        scores = {row.word: {} for row in lexical["M1"]}
        top3 = {}
        for model in modes:
            ranking = self.context.rerank(lexical["M1"], left=left, right=right) if model == "M2" else lexical[model]
            top3[model] = []
            for row in ranking:
                contextual = model == "M2"
                baseline = row.baseline if contextual else row
                scores[row.word][model] = Score(rank=row.rank, log_score=_finite(row.log_score),
                    log_error_likelihood=_finite(baseline.log_error_likelihood),
                    left_log_probability=row.left_log_probability if contextual else None,
                    right_log_probability=row.right_log_probability if contextual else None,
                    weighted_context=self.weight*row.context_score if contextual else None)
                if isfinite(row.log_score) and len(top3[model]) < 3:
                    top3[model].append(row.word)
        candidates = [CandidateRow(word=row.word, edit_distance=row.edit_distance, log_prior=row.log_prior,
                      unigram_probability=row.unigram_probability, error_likelihood=row.error_likelihood,
                      scores=scores[row.word]) for row in lexical["M1"]]
        state = "ok" if all(top3.values()) else ("no_finite_suggestions" if candidates else "no_candidates")
        return Correction(mode="context" if selected else "word", original_input=original, observed=observed,
                          observed_in_vocabulary=observed in self.generator.vocabulary, selected_token=selected,
                          left_context=left, right_context=right, candidate_count=len(candidates), candidates=candidates,
                          top3=top3, status=state, duration_ms=(perf_counter()-start)*1000, lexical_cache_hit=hit)

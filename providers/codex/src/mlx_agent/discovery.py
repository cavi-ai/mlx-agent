"""Model discovery, filtering, ranking, and cached structured Scout results."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path

from .contracts import ResultEnvelope
from .host import HostInventory
from .huggingface import HuggingFaceClient
from .local_status import match as local_match
from .models import (
    DISCOVERY_ROLES,
    REPUTABLE,
    TASK_ROLE_TYPES,
    base_name,
    classify,
    classify_roles,
    infer_quantization,
    pipeline_task_type,
    quant_rank,
    resolve_weight_bytes,
    resolve_reasoning,
    wiring,
)
from .taxonomy import PIPELINE_TYPES


CACHE_SCHEMA_VERSION = "2.1"
# Concurrent Hugging Face model inspections during one discovery.
INSPECTION_WORKERS = 6
CACHE_TTL_SECONDS = 24 * 60 * 60
# Ranking lenses: each orders candidates by its Hugging Face listing sort.
SORTS = {
    "downloads": "downloads",
    "trending": "trendingScore",
    "likes": "likes",
    "newest": "createdAt",
}


def role_pipeline_tag(role):
    """The Hugging Face pipeline tag a task role lists by: the first tag taxonomy maps to its task type."""
    task_type = TASK_ROLE_TYPES.get(role)
    if task_type is None:
        return None
    # Music models carry text-to-audio, which taxonomy also reads as speech.
    if task_type == "music_generation":
        return "text-to-audio"
    return next((tag for tag, mapped in PIPELINE_TYPES.items() if mapped == task_type), None)


def _local_digest(records):
    """A stable fingerprint of the local models a response was built against."""
    rows = sorted(records, key=lambda record: record["path"])
    return hashlib.sha256(json.dumps(rows, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()[:20]


@dataclass(frozen=True)
class DiscoveryRequest:
    """Bounded, explicit discovery policy.  Legacy ``new`` and ``fast`` remain supported."""

    role: object = None
    memory_gb: object = None
    quantization: object = None
    licenses: object = None
    include_gated: bool = True
    publishers: object = None
    runtime: object = None
    refresh: bool = False
    offline: bool = False
    limit: int = 6
    new: bool = False
    fast: bool = False
    context_tokens: object = None
    sort: object = None
    search: object = None
    # Records from local_status.local_models; exclude_local drops present models before ranking.
    local_models: object = None
    exclude_local: bool = False

    def cache_request(self):
        """The reproducible request shape, excluding transport-only cache switches."""
        shape = {
            "role": self.role,
            "memory_gb": self.memory_gb,
            "quantization": _canonical_quantization(self.quantization),
            "licenses": _normalise_values(self.licenses),
            "include_gated": self.include_gated,
            "publishers": _normalise_values(self.publishers),
            "runtime": self.runtime,
            "limit": self.limit,
            "new": self.new,
            "fast": self.fast,
            "context_tokens": self.context_tokens,
        }
        # Lens keys appear only when set, so legacy cache entries keep their keys.
        if self.sort is not None:
            shape["sort"] = self.sort
        if _normalise_search(self.search) is not None:
            shape["search"] = _normalise_search(self.search)
        if self.local_models is not None:
            shape["local"] = _local_digest(self.local_models)
            shape["exclude_local"] = bool(self.exclude_local)
        return shape


def _normalise_search(value):
    text = " ".join(str(value).split()) if value is not None else ""
    return text or None


def _normalise_values(value):
    if value is None:
        return []
    if isinstance(value, str):
        return [value.lower()]
    return sorted(str(item).lower() for item in value)


def _canonical_quantization(value):
    if value is None:
        return None
    normalized = infer_quantization(str(value))
    return normalized or str(value).strip().lower()


def _utc_now():
    return datetime.now(timezone.utc)


def _parse_timestamp(value):
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00"))
    except (AttributeError, TypeError, ValueError):
        return None


def _community_bench_for(repo, chip):
    """Return the community bench entry matching repo and host chip, if any."""
    if not isinstance(repo, str) or not isinstance(chip, str) or not chip:
        return None
    try:
        from .bench import load_community_bench

        entry = load_community_bench().get((repo, chip))
    except Exception:
        return None
    if not isinstance(entry, dict) or entry.get("decode_toks") is None:
        return None
    result = dict(entry)
    result["chip"] = chip
    return result


def _kv_estimate(architecture, weight_bytes, budget_bytes, context_tokens):
    """Round display values only after checking the byte budget."""
    if not isinstance(architecture, dict):
        return None
    from .contextfit import (
        DEFAULT_DTYPE_BYTES,
        kv_bytes_per_token,
        kv_cache_bytes,
        max_context_tokens,
    )

    if kv_bytes_per_token(architecture) is None:
        return None
    block = {
        "max_context_tokens": max_context_tokens(architecture, weight_bytes, budget_bytes),
        "dtype_bytes": DEFAULT_DTYPE_BYTES,
        "src": "huggingface_model_metadata",
    }
    if "attention_layers" in architecture:
        block.update(attention_layers=architecture["attention_layers"],
                     recurrent_layers=architecture["recurrent_layers"],
                     recurrent_reserve_bytes=architecture.get("recurrent_reserve_bytes", 0))
    if context_tokens is not None:
        kv_bytes = kv_cache_bytes(architecture, context_tokens)
        block["context_tokens"] = context_tokens
        block["kv_gb"] = round(kv_bytes / 1e9, 1) if kv_bytes is not None else None
    return block


def _memory_fit(weight_bytes, budget_bytes, context_tokens, architecture, kv):
    if context_tokens is not None and architecture:
        cap = architecture.get("max_position_embeddings")
        if cap and context_tokens > cap:
            return False, "position_limit"
    if weight_bytes is None or budget_bytes is None:
        return None, "unknown"
    if weight_bytes >= budget_bytes:
        return False, "weights"
    if context_tokens is None:
        return True, "weights"
    if not kv or kv["max_context_tokens"] is None:
        return None, "context_unverified"
    if context_tokens > kv["max_context_tokens"]:
        return False, "context"
    if not architecture.get("max_position_embeddings"):
        return None, "context_unverified"
    return True, "context"


def _preview(repo, model, list_rank):
    """The listing evidence a ranking reads, available before any inspection."""
    return {
        "repo": repo,
        "trusted": repo.split("/", 1)[0].lower() in REPUTABLE,
        "qrank": quant_rank(repo),
        "downloads": model.get("downloads", 0),
        "likes": model.get("likes", 0),
        "list_rank": list_rank,
    }


def _estimates(ram, budget, kv_block):
    estimates = {"ram_gb": ram, "memory_budget_gb": budget, "headroom_fraction": 0.2}
    if kv_block is not None:
        estimates["kv"] = kv_block
    return estimates


class DiscoveryService:
    def __init__(self, host=None, huggingface=None, state_dir=None, cache_enabled=None, cache_ttl_seconds=CACHE_TTL_SECONDS):
        self._host = host
        self._huggingface = huggingface or HuggingFaceClient()
        injected_state_dir = state_dir or os.environ.get("MLX_AGENT_STATE_DIR")
        self._state_dir = Path(injected_state_dir) if injected_state_dir else None
        self._cache_enabled = self._state_dir is not None if cache_enabled is None else cache_enabled
        self._cache_ttl_seconds = cache_ttl_seconds

    @property
    def host(self):
        if self._host is None:
            self._host = HostInventory.detect(self._huggingface.http_get)
        return self._host

    def discover(self, request):
        cache = self._read_cache(request)
        if request.offline:
            if cache is None:
                return ResultEnvelope.fail(
                    "discover",
                    "offline_cache_missing",
                    "No cached discovery response matches this request.",
                    "Run discovery while online first, or remove --offline.",
                )
            data, stale = cache
            warnings = [_warning("stale_cache")] if stale else []
            return ResultEnvelope.ok("discover", self._response_data(request, data, "stale" if stale else "fresh"), warnings=warnings)
        if cache is not None and not cache[1] and not request.refresh:
            return ResultEnvelope.ok("discover", self._response_data(request, cache[0], "fresh"))

        host = self.host
        if request.sort is not None:
            list_sort = SORTS[request.sort]
        else:
            list_sort = "lastModified" if request.new else "trendingScore"
        search = _normalise_search(request.search)
        list_options = {"sort": list_sort}
        if search is not None:
            list_options["search"] = search
        pipeline_tag = role_pipeline_tag(request.role)
        if pipeline_tag is not None:
            list_options["pipeline_tag"] = pipeline_tag
        list_url_builder = getattr(self._huggingface, "list_models_url", None)
        list_url = (
            list_url_builder(limit_fetch=300, **list_options)
            if callable(list_url_builder) else None
        )
        try:
            raw = self._huggingface.list_models(**list_options)
        except Exception as error:
            return ResultEnvelope.fail(
                "discover",
                "network_unavailable",
                "HuggingFace query failed: {0}".format(error),
                "Check network access to huggingface.co and retry the discovery command.",
                retryable=True,
            )

        data = self._build_response(request, raw, host.to_dict(), list_url=list_url)
        self._write_cache(request, data)
        return ResultEnvelope.ok("discover", self._response_data(request, data, "refreshed" if request.refresh else "miss"))

    def _inspect_all(self, repos, *, context=False):
        """Inspect listed repositories concurrently; results keep the listing order."""
        if not repos:
            return {}
        with ThreadPoolExecutor(max_workers=min(INSPECTION_WORKERS, len(repos))) as pool:
            inspect = self._huggingface.inspect_model
            if context:
                inspect = getattr(self._huggingface, "inspect_context", inspect)
            return dict(zip(repos, pool.map(inspect, repos)))

    def _ranking(self, request):
        """The order every role list is sorted by; a lens keeps the Hugging Face order."""
        if request.sort is not None:
            return lambda candidate: (-candidate["list_rank"],)
        return self._selection_key

    def _build_response(self, request, raw, host_data, list_url=None):
        buckets = {role: [] for role in DISCOVERY_ROLES}
        rejected = {}
        seen_repo, seen_base = set(), {}
        rejection_limit = max(1, int(request.limit or 1)) * 3
        limit = max(0, int(request.limit))
        ranking = self._ranking(request)
        listed = []
        primary = {}
        excluded = []
        for model in raw:
            repo = model.get("id") or model.get("modelId")
            if not repo or repo in seen_repo:
                continue
            seen_repo.add(repo)
            list_rank = len(seen_repo) - 1
            tags = model.get("tags") or []
            role = classify(repo, model.get("pipeline_tag"), tags)
            # A task type without a discovery role (classification, segmentation) is never listed.
            if role is None:
                continue
            if request.role and request.role != "tool-use" and role != request.role:
                continue
            if request.sort == "newest" and repo.split("/", 1)[0].lower() not in REPUTABLE:
                continue
            # GGUF-only repositories carry no MLX weights, and their tree sums every quant file.
            if "gguf" in tags and "safetensors" not in tags:
                continue
            # Models already local in any version leave before ranking, so they never take a slot.
            if request.exclude_local and request.local_models is not None:
                presence = local_match(request.local_models, repo)
                if presence["status"] != "absent":
                    excluded.append({"repo": repo, "status": presence["status"], "basis": presence["basis"],
                                     "copies": [copy["path"] for copy in presence["copies"]]})
                    continue
            primary[repo] = role
            listed.append((repo, model, list_rank))
        # Walk in final rank order: a role list is settled once it holds `limit`
        # candidates, because every later candidate ranks below them.
        listed.sort(key=lambda entry: ranking(_preview(*entry)), reverse=True)
        wanted = (request.role,) if request.role else DISCOVERY_ROLES
        remaining = {role: 0 for role in DISCOVERY_ROLES}
        for repo, _model, _rank in listed:
            remaining[primary[repo]] += 1
        unprocessed = len(listed)

        def open_roles():
            return {
                role for role in wanted
                if len(buckets[role]) < limit
                and (remaining[role] if role != "tool-use" else unprocessed) > 0
            }

        position = 0
        while position < len(listed):
            still_open = open_roles()
            if not still_open:
                break
            if request.fast:
                batch_size = len(listed)
            else:
                deficit = sum(limit - len(buckets[role]) for role in still_open)
                batch_size = max(INSPECTION_WORKERS, deficit)
            batch = []
            while position < len(listed) and len(batch) < batch_size:
                entry = listed[position]
                position += 1
                remaining[primary[entry[0]]] -= 1
                unprocessed -= 1
                # A repository whose role list is settled can still join tool-use.
                if primary[entry[0]] in still_open or "tool-use" in still_open:
                    batch.append(entry)
            enrichments = {} if request.fast else self._inspect_all(
                [repo for repo, _model, _rank in batch], context=request.context_tokens is not None)
            self._accept_batch(
                batch, enrichments, request, host_data, list_url,
                buckets, rejected, seen_base, rejection_limit, ranking,
            )

        for role in buckets:
            buckets[role].sort(key=ranking, reverse=True)
            buckets[role] = buckets[role][:limit]

        response = {
            "host": host_data,
            "fast": request.fast,
            "roles": {role: items for role, items in buckets.items() if items},
            "rejected": rejected,
            "request": request.cache_request(),
        }
        if request.local_models is not None:
            response["local"] = {
                "models": len(request.local_models),
                "exclude_local": bool(request.exclude_local),
                "excluded": excluded,
            }
        return response

    def _accept_batch(self, batch, enrichments, request, host_data, list_url,
                      buckets, rejected, seen_base, rejection_limit, ranking):
        for repo, model, list_rank in batch:
            enrichment = {} if request.fast else enrichments[repo]
            roles, tool_use = classify_roles(repo, enrichment, model.get("pipeline_tag"), model.get("tags") or ())
            selected_roles = (
                (request.role,) if request.role in roles else ()
            ) if request.role else roles
            if not selected_roles:
                continue
            accepted = False
            rejected_candidate = None
            for role in selected_roles:
                candidate = self._candidate(
                    repo,
                    model,
                    role,
                    roles,
                    tool_use,
                    host_data,
                    enrichment,
                    request,
                    list_url,
                    list_rank,
                )
                reasons = self._rejection_reasons(candidate, request)
                candidate["rejection_reasons"] = reasons
                if reasons:
                    rejected_candidate = rejected_candidate or candidate
                    continue
                accepted = True
                key = (role, candidate["base"])
                current = seen_base.get(key)
                if current is not None:
                    if ranking(candidate) > ranking(current):
                        buckets[role].remove(current)
                        buckets[role].append(candidate)
                        seen_base[key] = candidate
                    continue
                seen_base[key] = candidate
                buckets[role].append(candidate)
            if not accepted and rejected_candidate is not None:
                if len(rejected) < rejection_limit:
                    rejected[repo] = rejected_candidate

    def _candidate(
        self,
        repo,
        model,
        role,
        roles,
        tool_use,
        host_data,
        enrichment,
        request,
        list_url=None,
        list_rank=0,
    ):
        weight_bytes, ram_source = resolve_weight_bytes(repo, enrichment)
        ram = round(weight_bytes / 1e9, 1) if weight_bytes is not None else None
        reasoning, reason_source = resolve_reasoning(repo, enrichment)
        publisher = repo.split("/", 1)[0].lower()
        quantization = infer_quantization(repo)
        downloads = model.get("downloads", 0)
        likes = model.get("likes", 0)
        trusted = publisher in REPUTABLE
        budget = request.memory_gb if request.memory_gb is not None else host_data.get("ram_gb")
        usable_bytes = Decimal(str(budget)) * 800_000_000 if budget is not None else None
        budget_bytes = int(usable_bytes) if usable_bytes is not None and usable_bytes.is_finite() else None
        architecture = enrichment.get("architecture")
        kv_block = _kv_estimate(architecture, weight_bytes, budget_bytes, request.context_tokens)
        if kv_block and enrichment.get("architecture_source"):
            kv_block["src"] = enrichment["architecture_source"]
        fits, basis = _memory_fit(weight_bytes, budget_bytes, request.context_tokens, architecture, kv_block)
        community_bench = _community_bench_for(repo, host_data.get("chip"))
        rank_score = (1000000 if trusted else 0) + (quant_rank(repo) * 10000) + min(downloads, 9999) + min(likes, 999)
        metadata_available = enrichment.get("metadata_available") is True
        gated_status = "unknown"
        if metadata_available:
            gated_status = "gated" if enrichment.get("gated") else "public"
        facts = {
            "repository": repo,
            "downloads": downloads,
            "likes": likes,
            "gated": gated_status,
            "license": enrichment.get("license") if metadata_available else None,
        }
        if enrichment.get("tree_available") is True and enrichment.get("weight_bytes"):
            facts["weight_bytes"] = enrichment["weight_bytes"]
        pipeline_tag = model.get("pipeline_tag")
        if pipeline_tag:
            facts["pipeline_tag"] = pipeline_tag
        task_type = pipeline_task_type(repo, pipeline_tag, model.get("tags") or ())
        role_source = "pipeline_tag" if task_type not in (None, "text_llm", "vision_language") else "name"
        candidate = {
            # Legacy report keys.
            "repo": repo,
            "role": role,
            "roles": list(roles),
            "downloads": downloads,
            "likes": likes,
            "trusted": trusted,
            "base": base_name(repo),
            "qrank": quant_rank(repo),
            "est_ram_gb": ram,
            "ram_src": ram_source,
            "fits": fits,
            "reasoning": reasoning,
            "reason_src": reason_source,
            "gated": enrichment.get("gated") if metadata_available else None,
            "license": facts["license"],
            "wiring": wiring(repo, role, host_data),
            # Explainable structured fields. Memory remains an estimate, even when
            # the weights came from a measured file-size listing.
            "facts": facts,
            "estimates": dict(_estimates(ram, budget, kv_block), fit_basis=basis),
            "tool_use": tool_use,
            "heuristics": {
                "role": role,
                "primary_role": roles[0],
                "roles": list(roles),
                "quantization": quantization,
                "trusted_publisher": trusted,
            },
            "provenance": self._provenance(
                repo,
                role,
                tool_use,
                enrichment,
                request.fast,
                ram_source,
                reason_source,
                list_url,
                role_source,
            ),
            "rank_score": rank_score,
            # Position in the Hugging Face listing for the requested sort.
            "list_rank": list_rank,
            "selection_reasons": self._selection_reasons(role, quantization, trusted, fits, request.sort, basis),
            "rejection_reasons": [],
        }
        if community_bench is not None:
            candidate["community_bench"] = community_bench
        if request.local_models is not None:
            candidate["local"] = local_match(request.local_models, repo, facts.get("weight_bytes"))
        return candidate

    @staticmethod
    def _provenance(
        repo,
        role,
        tool_use,
        enrichment,
        fast,
        ram_source,
        reason_source,
        list_url=None,
        role_source="name",
    ):
        encoded = repo.replace("/", "%2F")
        records = [{
            "source": "huggingface_model_list",
            "url": list_url or "https://huggingface.co/api/models",
            "fields": ["repository", "downloads", "likes"],
        }]
        if not fast and enrichment.get("metadata_available") is True:
            metadata_fields = ["gated", "license"]
            if reason_source in ("chat_template", "tags", "checked"):
                metadata_fields.append("reasoning")
            if tool_use["source"] in ("chat_template", "tags", "checked"):
                metadata_fields.append("tool_use")
            records.append({
                "source": "huggingface_model_metadata",
                "url": enrichment.get("metadata_url") or "https://huggingface.co/api/models/{0}".format(encoded),
                "fields": metadata_fields,
            })
        if not fast and enrichment.get("tree_available") is True and enrichment.get("weight_bytes"):
            records.append({
                "source": "huggingface_repository_tree",
                "url": enrichment.get("tree_url") or "https://huggingface.co/api/models/{0}/tree/main?recursive=true".format(encoded),
                "fields": ["weight_bytes"],
            })
        if role_source == "pipeline_tag":
            role_basis = "primary role from Hugging Face pipeline tag"
        elif tool_use["source"] in ("chat_template", "tags", "checked"):
            role_basis = (
                "primary role from repository name; tool-use signal from "
                "Hugging Face metadata ({0})"
            ).format(tool_use["source"])
        elif tool_use["source"] == "name":
            role_basis = "primary role and tool-use signal from repository name"
        else:
            role_basis = "primary role from repository name; no tool-use signal"
        records.append({
            "source": "local_role_derivation",
            "fields": ["role", "roles", "primary_role"],
            "basis": role_basis,
        })
        name_fields = ["quantization", "trusted_publisher"]
        if tool_use["source"] == "name":
            name_fields.append("tool_use")
        if reason_source == "name":
            name_fields.append("reasoning")
        records.append({
            "source": "local_name_derivation",
            "fields": name_fields,
        })
        records.append({
            "source": "local_memory_estimate",
            "fields": ["ram_gb", "fits"],
            "basis": ram_source or "unavailable",
        })
        records.append({
            "source": "local_ranking_derivation",
            "fields": ["rank_score", "selection_reasons", "rejection_reasons"],
        })
        return records

    @staticmethod
    def _selection_reasons(role, quantization, trusted, fits, sort=None, basis="weights"):
        reasons = ["role membership: {0}".format(role)]
        if sort is not None:
            reasons.append("ranked by Hugging Face {0} order".format(sort))
        if quantization:
            reasons.append("quantization inferred from repository name: {0}".format(quantization))
        if trusted:
            reasons.append("publisher is in the configured reputable set")
        if fits and basis == "context":
            reasons.append("estimated weights and requested context fit with headroom")
        elif fits:
            reasons.append("estimated weights fit within the memory budget with headroom")
        return reasons

    @staticmethod
    def _selection_key(candidate):
        # The final repository ID makes ranking stable across equal evidence.
        return (candidate["trusted"], candidate["qrank"], candidate["downloads"], candidate["likes"], candidate["repo"])

    @staticmethod
    def _rejection_reasons(candidate, request):
        reasons = []
        licenses = set(_normalise_values(request.licenses))
        publishers = set(_normalise_values(request.publishers))
        wanted_quantization = _canonical_quantization(request.quantization)
        if not request.include_gated and candidate["facts"]["gated"] == "gated":
            reasons.append("gated")
        if not request.include_gated and candidate["facts"]["gated"] == "unknown":
            reasons.append("gated_status_unknown")
        if licenses and (candidate["license"] or "").lower() not in licenses:
            reasons.append("license")
        if publishers and candidate["repo"].split("/", 1)[0].lower() not in publishers:
            reasons.append("publisher")
        if wanted_quantization and candidate["heuristics"]["quantization"] != wanted_quantization:
            reasons.append("quantization")
        if request.memory_gb is not None and candidate["fits"] is False:
            reasons.append("position_limit" if candidate["estimates"]["fit_basis"] == "position_limit" else "memory_budget")
        if request.runtime and not HostInventory.runtime_supports(request.runtime, candidate["heuristics"]["role"]):
            reasons.append("runtime")
        return reasons

    def _cache_path(self, request):
        encoded = json.dumps(request.cache_request(), sort_keys=True, separators=(",", ":")).encode("utf-8")
        return self._state_dir / "discovery-{0}.json".format(hashlib.sha256(encoded).hexdigest()[:20])

    def _read_cache(self, request):
        if not self._cache_enabled:
            return None
        try:
            payload = json.loads(self._cache_path(request).read_text())
            if (not isinstance(payload, dict) or payload.get("schema_version") != CACHE_SCHEMA_VERSION
                    or payload.get("request") != request.cache_request()):
                return None
            fetched_at = _parse_timestamp(payload.get("fetched_at"))
            if fetched_at is None or not isinstance(payload.get("response"), dict):
                return None
            stale = (_utc_now() - fetched_at).total_seconds() > self._cache_ttl_seconds
            return payload["response"], stale
        except (OSError, TypeError, ValueError, json.JSONDecodeError):
            return None

    def _write_cache(self, request, response):
        if not self._cache_enabled:
            return
        try:
            self._state_dir.mkdir(parents=True, exist_ok=True)
            payload = {
                "schema_version": CACHE_SCHEMA_VERSION,
                "fetched_at": _utc_now().isoformat(),
                "request": request.cache_request(),
                "response": response,
            }
            destination = self._cache_path(request)
            with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=str(destination.parent), delete=False) as temporary:
                json.dump(payload, temporary, sort_keys=True)
                temporary.flush()
                os.fsync(temporary.fileno())
                temporary_name = temporary.name
            os.replace(temporary_name, destination)
        except OSError:
            # Discovery evidence is still useful if the local cache cannot be written.
            return

    def _cached_data(self, response, status):
        data = dict(response)
        data["cache"] = {"status": status, "ttl_seconds": self._cache_ttl_seconds}
        return data

    def _response_data(self, request, response, status):
        if not self._cache_enabled and self._legacy_compatible(request):
            return {key: response[key] for key in ("host", "fast", "roles")}
        return self._cached_data(response, status)

    @staticmethod
    def _legacy_compatible(request):
        return (
            request.memory_gb is None
            and request.quantization is None
            and request.licenses is None
            and request.include_gated
            and request.publishers is None
            and request.runtime is None
            and request.sort is None
            and _normalise_search(request.search) is None
            and request.local_models is None
            and not request.refresh
            and not request.offline
        )


def _warning(code):
    return {"code": code, "message": "Cached discovery response is older than the 24 hour TTL."}

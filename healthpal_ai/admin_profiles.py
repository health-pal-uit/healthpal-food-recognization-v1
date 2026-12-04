"""Runtime model selection for a single recognition worker."""

import json
import hmac
import os
import threading
from typing import Literal

from fastapi import APIRouter, Depends, Request as ApiRequest
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, ConfigDict
from starlette.concurrency import run_in_threadpool

from .model_bundle import BUNDLED_RELEASES
from .service import ServiceError


class ProfileChange(BaseModel):
    model_config = ConfigDict(extra="forbid")

    release_profile: Literal["main10", "main15-preview"]


def profile_status(service):
    return {
        "release_profile": service.release_profile,
        "model_version": service.manifest["model_version"],
        "policy_validation_status": service.config.get("validation_status", "measured_main10"),
        "target_labels": service.config["target_labels"],
        "available_profiles": BUNDLED_RELEASES,
        "ready": service.ready,
    }


def admin_profile_router(factory, logger):
    router = APIRouter(prefix="/internal/v1/recognition-profile", include_in_schema=False)
    bearer = HTTPBearer(auto_error=False)
    switch_lock = threading.Lock()

    async def authorize(authorization: HTTPAuthorizationCredentials = Depends(bearer)):
        token = os.environ.get("HEALTHPAL_AI_ADMIN_TOKEN", "")
        if len(token) < 32:
            raise ServiceError("model_switch_disabled", "Model switching is unavailable.", 503)
        if authorization is None or not hmac.compare_digest(
            authorization.credentials.encode(), token.encode(),
        ):
            raise ServiceError("service_auth_required", "Service authentication is required.", 401)

    @router.get("", dependencies=[Depends(authorize)])
    async def get_profile(request: ApiRequest):
        return profile_status(request.app.state.recognizer)

    def activate(state, profile, request_id):
        if not switch_lock.acquire(blocking=False):
            raise ServiceError("model_switch_in_progress", "A model switch is already running.", 409, True)
        try:
            current = state.recognizer
            if current.release_profile == profile and current.ready:
                return profile_status(current)
            try:
                replacement = factory(release_profile=profile)
                replacement.start()
                if not replacement.ready:
                    raise RuntimeError("Model did not become ready")
            except Exception:
                logger.exception("Profile activation failed for %s", profile)
                raise ServiceError("model_switch_failed", "Could not load the requested model.", 503, True) from None
            state.recognizer = replacement
            logger.info(json.dumps({
                "event": "recognition_profile_changed", "request_id": request_id,
                "previous_profile": current.release_profile, "release_profile": profile,
            }))
            return profile_status(replacement)
        finally:
            switch_lock.release()

    @router.put("", dependencies=[Depends(authorize)])
    async def change_profile(request: ApiRequest, change: ProfileChange):
        return await run_in_threadpool(activate, request.app.state, change.release_profile, request.state.request_id)

    return router

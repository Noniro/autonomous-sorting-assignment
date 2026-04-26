from enum import IntEnum


class ResponseCode(IntEnum):
    # ── Success ───────────────────────────────────────────────────────
    AT_TARGET      = 200
    GRASP_SUCCESS  = 201
    PLACE_SUCCESS  = 202

    # ── Motion errors ─────────────────────────────────────────────────
    IK_UNREACHABLE = 401
    COLLISION      = 402

    # ── Grasp errors ──────────────────────────────────────────────────
    OBJECT_SLIPPED = 403
    MISSING_OBJ    = 404

    # ── Placement errors ──────────────────────────────────────────────
    DOES_NOT_FIT   = 405
    OBJECT_FELL    = 406

    def is_success(self) -> bool:
        return self.value < 300

    def is_error(self) -> bool:
        return self.value >= 400

    def __str__(self) -> str:
        return f"{self.value}: {self.name}"

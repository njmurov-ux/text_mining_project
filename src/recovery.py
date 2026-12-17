"""Phase 5 error recovery. Not executed in the pilot."""


class RecoveryNotRun(RuntimeError):
    pass


def run_recovery(*_args, **_kwargs):
    raise RecoveryNotRun(
        "Adaptive recovery is Phase 5. It is not part of the pilot, and no retry threshold has been selected."
    )

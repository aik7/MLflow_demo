from ray.tune.schedulers import ASHAScheduler, FIFOScheduler, HyperBandScheduler

def build_scheduler(scfg, max_epochs: int):
    stype = str(scfg.get("type", "asha")).lower()

    if stype in ("none", "fifo"):
        return FIFOScheduler()

    if stype == "asha":
        return ASHAScheduler(
            grace_period=int(scfg.grace_period),
            reduction_factor=int(scfg.reduction_factor),
            max_t=int(max_epochs),
        )

    if stype == "hyperband":
        return HyperBandScheduler(
            max_t=int(getattr(scfg, "max_t", max_epochs)),
            reduction_factor=int(getattr(scfg, "reduction_factor", 3)),
        )

    raise ValueError(f"Unknown scheduler type: {stype}")

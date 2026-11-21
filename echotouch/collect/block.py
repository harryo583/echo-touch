"""A gesture block: a LiveSession plus a randomised trial list and an end-of-block QC report."""

from __future__ import annotations

from echotouch.collect.qc import format_summary, parse_trials, summarize
from echotouch.collect.session import LiveSession, write_json


class BlockSession(LiveSession):
    def __init__(self, *, trials: list[dict], timing: dict, condition: str | None, cond_cfg: dict | None, **kw):
        self.trials = trials
        self.timing = timing
        self.condition = condition
        self.cond_cfg = cond_cfg or {}
        extra = kw.pop("meta_extra", {}) or {}
        extra.update(
            {
                "condition": condition,
                "distance": self.cond_cfg.get("distance"),
                "distance_cm": self.cond_cfg.get("distance_cm"),
                "background": self.cond_cfg.get("background"),
                "timing": timing,
                "n_trials_planned": len(trials),
            }
        )
        super().__init__(meta_extra=extra, **kw)
        self.qc: dict | None = None
        self.qc_text = ""

    def finish(self, status: str) -> dict:
        meta = super().finish(status)
        if not self.started:
            return meta
        trials = parse_trials(self.log.events)
        q = summarize(trials, self.monitor.events(), self.fs, self.timing, self.collect_cfg["qc"])
        q["floor_db"] = self.monitor.floor_db
        q["source"] = "live"
        write_json(self.dir / "qc.json", q)
        self.qc = q
        self.qc_text = format_summary(q, meta)
        meta["qc_single_event_frac"] = q["single_event_frac"]
        meta["n_trials_valid"] = sum(1 for t in trials if t["valid"])
        write_json(self.dir / "meta.json", meta)
        return meta

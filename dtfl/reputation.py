"""Reputation management, client exclusion and (optional) re-admission (Section 3.7).

Exclusion (unchanged): reputation <= threshold AND >= min_consecutive consecutive detections
AND >= min_total detections.

Re-admission (method full_t only, readmission: true): an excluded client is kept on PROBATION.
It still trains and its update is inspected by the DT, but the update is never aggregated.
After `readmit_after` consecutive accepted (clean) probation rounds, the client is re-admitted
with reputation `readmit_reputation` and its detection counters reset.
"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class ClientRecord:
    reputation: float
    consecutive: int = 0
    total: int = 0
    excluded: bool = False
    excluded_round: int | None = None
    ever_excluded: bool = False
    clean_streak: int = 0
    readmissions: int = 0
    history: list = field(default_factory=list)   # DT behavioural history (probabilities)


class ReputationManager:
    def __init__(self, n_clients: int, cfg: dict, readmission: bool = False):
        self.cfg = cfg
        self.readmission = readmission
        self.clients = {k: ClientRecord(float(cfg["initial"])) for k in range(n_clients)}

    def active_clients(self) -> list[int]:
        return [k for k, r in self.clients.items() if not r.excluded]

    def probation_clients(self) -> list[int]:
        return [k for k, r in self.clients.items() if r.excluded] if self.readmission else []

    def history(self, k: int) -> list[float]:
        return self.clients[k].history

    def update(self, k: int, blocked: bool, prob: float, rnd: int) -> dict:
        c, r = self.cfg, self.clients[k]
        r.history.append(float(prob))
        if blocked:
            r.reputation -= c["penalty"]
            r.consecutive += 1
            r.total += 1
        else:
            r.reputation += c["reward"]
            r.consecutive = 0
        r.reputation = float(min(max(r.reputation, 0.0), float(c["initial"])))   # clip[0,100]
        newly = False
        if (not r.excluded and rnd >= int(c.get("warmup_rounds", 0))
                and r.reputation <= c["threshold"]
                and r.consecutive >= c["min_consecutive"] and r.total >= c["min_total"]):
            r.excluded, r.excluded_round, newly = True, rnd, True
            r.ever_excluded, r.clean_streak = True, 0
        return self._info(r, newly=newly)

    def update_probation(self, k: int, blocked: bool, prob: float, rnd: int) -> dict:
        """Excluded client on probation: inspected, never aggregated; may be re-admitted."""
        c, r = self.cfg, self.clients[k]
        r.history.append(float(prob))
        r.clean_streak = 0 if blocked else r.clean_streak + 1
        readmitted = False
        if r.clean_streak >= int(c.get("readmit_after", 3)):
            r.excluded, r.readmissions, readmitted = False, r.readmissions + 1, True
            r.reputation = float(c.get("readmit_reputation", 60))
            r.consecutive = r.total = r.clean_streak = 0
        return self._info(r, readmitted=readmitted, probation=True)

    @staticmethod
    def _info(r: ClientRecord, newly=False, readmitted=False, probation=False) -> dict:
        return {"reputation": r.reputation, "consecutive": r.consecutive, "total_detections": r.total,
                "excluded": r.excluded, "newly_excluded": newly, "readmitted": readmitted,
                "probation": probation}

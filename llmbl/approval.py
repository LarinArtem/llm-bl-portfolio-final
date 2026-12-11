"""The human approval gate (workflow steps 7, 9 and 10).

The pipeline can only propose. Orders exist only after a named person records
an approval here, and the record is tied to the exact proposal that was
reviewed: if the proposal file changed after it was generated, approval is
refused. Nothing in this project sends orders anywhere; the approved order
list is a file for the trading desk's own systems.
"""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd


class ApprovalError(RuntimeError):
    pass


def record_decision(run_dir: str | Path, reviewer: str, decision: str, comment: str = "",
                    acknowledge_waivers: bool = False, exception_approver: str = "") -> dict:
    run = Path(run_dir)
    manifest = json.loads((run / "manifest.json").read_text())
    if decision not in ("approve", "reject"):
        raise ApprovalError("decision must be 'approve' or 'reject'")
    if not reviewer.strip():
        raise ApprovalError("a named reviewer is required")
    if (run / "approval.json").exists():
        raise ApprovalError("a decision is already recorded for this run; generate a new proposal to change it")
    digest = hashlib.sha256((run / "proposal.csv").read_bytes()).hexdigest()
    if digest != manifest["proposal_sha256"]:
        raise ApprovalError("proposal.csv was modified after it was generated; re-run the pipeline "
                            "(use config/overrides.yaml to change views, so that the change is logged)")
    status = manifest["status"]
    if decision == "approve":
        if status == "NO_PROPOSAL":
            raise ApprovalError("there is no proposal to approve")
        if status == "PENDING_APPROVAL_WAIVER_REQUIRED" and not acknowledge_waivers:
            raise ApprovalError("IPS limits were relaxed for this proposal: " + "; ".join(manifest["relaxations"])
                                + ". Re-run with --acknowledge-waivers to sign them off.")
        if status == "ESCALATE_COMPLIANCE_BREACH" and not exception_approver.strip():
            raise ApprovalError("this proposal breaches the IPS; it can only be approved as a policy exception "
                                "by the CCO (--exception-approver NAME)")
    record = {
        "decision": decision, "reviewer": reviewer, "comment": comment,
        "decided_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "proposal_sha256": digest, "proposal_status": status,
        "waivers_acknowledged": manifest["relaxations"] if acknowledge_waivers else [],
        "exception_approver": exception_approver,
    }
    (run / "approval.json").write_text(json.dumps(record, indent=1))
    if decision == "approve":
        tr = pd.read_csv(run / "proposal.csv", index_col=0)
        orders = tr[tr["action"] != "HOLD"][["action", "shares", "trade_usd", "current", "target", "price"]]
        orders.to_csv(run / "approved_orders.csv")
        tr[["target"]].rename(columns={"target": "weight"}).to_csv(run / "approved_target_weights.csv")
        record["orders"] = len(orders)
    return record

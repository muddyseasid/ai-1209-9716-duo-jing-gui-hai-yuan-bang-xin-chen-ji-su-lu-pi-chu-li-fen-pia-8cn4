from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Iterable, Mapping

from poly_cvd_deposit.belljar_lot_in import BelljarLotIngestor, RodSensorReading, WindowSpec, parse_reading
from poly_cvd_deposit.cvd_version_wal import (
    CvdVersionWalStore,
    FrozenLotInfo,
    LotRecoveryReceipt,
    OptimisticLockError,
    PolicySnapshot,
    PolicyVersionMismatchError,
    RestoredLotInfo,
    RetractReceipt,
    RollbackReceipt,
    IdempotencyConflictError,
)
from poly_cvd_deposit.deposition_accum import DepositionGradientAccumulator
from poly_cvd_deposit.popcorn_defect_gate import PopcornDefectGate
from poly_cvd_deposit.rod_bench_replay import RodBenchReplaySuite
from poly_cvd_deposit.rod_bench_replay.service import generate_synthetic_readings
from poly_cvd_deposit.rod_canonical_agg import RodCanonicalAggregator
from poly_cvd_deposit.trichloro_norm import TrichloroNormalizer


def _load_defaults(config_path: str | Path | None = None) -> dict[str, object]:
    if config_path is not None:
        target = Path(config_path)
    else:
        target = Path(__file__).resolve().parents[2] / "config" / "defaults.json"
    if target.is_file():
        return json.loads(target.read_text(encoding="utf-8"))
    return {}


def _build_initial_policy(cfg: dict[str, object]) -> PolicySnapshot:
    weights_raw = cfg.get("default_weights", [0.42, 0.31, -0.18, 0.14])
    return PolicySnapshot(
        policy_version=str(cfg.get("policy_version", "cvd-v1.0")),
        revision=1,
        status="ACTIVE",
        weights=tuple(float(v) for v in weights_raw),
        bias=float(cfg.get("default_bias", 0.25)),
        step_count=0,
        learning_rate=float(cfg.get("learning_rate", 0.08)),
        lr_decay_gamma=float(cfg.get("lr_decay_gamma", 0.96)),
        l2_regularization=float(cfg.get("l2_regularization", 0.002)),
        gradient_clip_norm=float(cfg.get("gradient_clip_norm", 2.5)),
        popcorn_z_quarantine=float(cfg.get("popcorn_z_quarantine", 4.5)),
        popcorn_z_attenuate=float(cfg.get("popcorn_z_attenuate", 2.4)),
        long_tail_floor_weight=float(cfg.get("long_tail_floor_weight", 0.35)),
        min_scale_floor=float(cfg.get("min_scale_floor", 1e-6)),
    )


def _compute_payload_digest(
    lot_id: str,
    window: WindowSpec,
    readings: list[RodSensorReading],
) -> str:
    canonical = sorted(readings, key=lambda r: (1 if r.is_padding else 0, r.canonical_key()))
    payload = {
        "lot_id": lot_id,
        "window": [window.window_start_ms, window.window_end_ms, window.late_grace_ms],
        "readings": [
            [
                r.reading_id,
                r.furnace_id,
                r.rod_slot,
                r.timestamp_ms,
                r.tcs_h2_ratio,
                r.rod_temp_c,
                r.current_density,
                r.chamber_kpa,
                r.deposit_rate_um_hr,
                r.sample_weight,
                r.is_padding,
            ]
            for r in canonical
        ],
    }
    encoded = json.dumps(payload, separators=(",", ":"), allow_nan=True).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


class PolyCvdCoordinator:
    """End-to-end orchestrator wiring ingestion, normalization, aggregation, accumulation, gate, and WAL."""

    def __init__(
        self,
        db_path: str | Path | None = None,
        config_path: str | Path | None = None,
    ) -> None:
        cfg = _load_defaults(config_path)
        resolved_db = str(db_path if db_path is not None else os.environ.get("CVD_DB_PATH", ":memory:"))
        self._micro_batch_size = int(cfg.get("micro_batch_size", 16))
        self._sentinels = tuple(float(v) for v in cfg.get("sentinel_values", [-9999.0, -999.0, 99999.0]))
        self._feed_ratio_band = (
            float(cfg.get("feed_ratio_calibration_min", 0.10)),
            float(cfg.get("feed_ratio_calibration_max", 0.30)),
        )
        self._wal = CvdVersionWalStore(resolved_db, initial_policy=_build_initial_policy(cfg))
        self._ingestor = BelljarLotIngestor(default_batch_size=self._micro_batch_size)
        self._normalizer = TrichloroNormalizer(sentinels=self._sentinels)
        self._aggregator = RodCanonicalAggregator()
        self._accumulator = DepositionGradientAccumulator()
        self._gate = PopcornDefectGate()
        self._bench_suite = RodBenchReplaySuite()

    @property
    def wal(self) -> CvdVersionWalStore:
        return self._wal

    @property
    def bench_suite(self) -> RodBenchReplaySuite:
        return self._bench_suite

    def close(self) -> None:
        self._wal.close()

    def get_state(self) -> dict[str, object]:
        snap = self._wal.get_active_snapshot()
        commits = self._wal.list_commits(limit=10)
        return {
            "active_policy": snap.to_dict(),
            "recent_commit_count": len(commits),
            "latest_commit": commits[0].to_dict() if commits else None,
        }

    def get_audit(self, limit: int = 50) -> dict[str, object]:
        commits = self._wal.list_commits(limit=limit)
        entries = self._wal.list_audit_entries(limit=limit)
        return {
            "commits": [c.to_dict() for c in commits],
            "audit_entries": [e.to_dict() for e in entries],
        }

    def publish_policy(
        self,
        new_policy_version: str,
        expected_revision: int,
        updates: dict[str, float] | None = None,
    ) -> PolicySnapshot:
        return self._wal.publish_policy_version(new_policy_version, expected_revision, updates)

    def rollback_policy(self, target_revision: int, reason: str = "operator_rollback") -> RollbackReceipt:
        return self._wal.rollback_to_revision(target_revision, reason=reason)

    def retract_lot(self, lot_id: str, reason: str = "late_lot_retraction") -> RetractReceipt:
        return self._wal.retract_lot(lot_id, reason=reason)

    def _evaluate_recovery_evidence(
        self,
        lot_id: str,
        record_digest: str,
        entry: Mapping[str, object],
    ) -> tuple[list[RodSensorReading] | None, WindowSpec | None, str | None, FrozenLotInfo | None]:
        """Validate re-submitted evidence for a frozen lot before any pipeline rerun.

        Returns (parsed, window, digest, None) when the evidence is admissible, or
        (None, None, None, FrozenLotInfo) with the reason the lot must stay frozen.
        """
        raw_readings = entry.get("readings")
        raw_window = entry.get("window")
        if not raw_readings or not isinstance(raw_window, (Mapping, WindowSpec)):
            return None, None, None, FrozenLotInfo(lot_id, "no_evidence_submitted")
        try:
            win = (
                raw_window
                if isinstance(raw_window, WindowSpec)
                else WindowSpec(
                    window_start_ms=int(raw_window["window_start_ms"]),
                    window_end_ms=int(raw_window["window_end_ms"]),
                    late_grace_ms=int(raw_window.get("late_grace_ms", 0)),
                )
            )
            parsed = [parse_reading(r) for r in raw_readings]  # type: ignore[union-attr]
        except (KeyError, TypeError, ValueError) as exc:
            return None, None, None, FrozenLotInfo(lot_id, "invalid_evidence_payload", str(exc))
        digest = _compute_payload_digest(lot_id, win, parsed)
        if digest != record_digest:
            return None, None, None, FrozenLotInfo(
                lot_id, "evidence_digest_mismatch", "evidence does not reproduce the committed payload"
            )
        accepted, _ = self._ingestor.gate_window(parsed, win)
        valid_readings, *_ = self._normalizer.filter_valid_readings(accepted)
        if not valid_readings:
            return None, None, None, FrozenLotInfo(lot_id, "no_valid_readings_in_window")
        lo, hi = self._feed_ratio_band
        offenders = [r for r in valid_readings if not (lo <= r.tcs_h2_ratio <= hi)]
        if offenders:
            return None, None, None, FrozenLotInfo(
                lot_id,
                "feed_ratio_out_of_calibration",
                f"{len(offenders)}/{len(valid_readings)} readings outside [{lo}, {hi}]",
            )
        return parsed, win, digest, None

    def recover_frozen_lots(
        self,
        lots: Iterable[Mapping[str, object]],
        *,
        recovery_id: str | None = None,
        expected_revision: int | None = None,
        batch_size: int | None = None,
    ) -> dict[str, object]:
        """Selectively restore frozen lots whose re-submitted evidence re-passes the pipeline.

        Each admissible lot is recomputed under the current active snapshot and committed
        with an optimistic-lock revision check inside the WAL transaction, so a concurrent
        rollback/retraction leaves the lot frozen instead of posting a stale result. Lots
        with insufficient evidence stay FROZEN and are enumerated on the receipt.
        """
        active0 = self._wal.get_active_snapshot()
        base_rev = active0.revision if expected_revision is None else int(expected_revision)
        if base_rev != active0.revision:
            raise OptimisticLockError(f"Recovery base revision {base_rev} != active {active0.revision}")
        chunk_size = batch_size or self._micro_batch_size

        restored: list[RestoredLotInfo] = []
        still_frozen: list[FrozenLotInfo] = []
        skipped: list[FrozenLotInfo] = []

        for entry in lots:
            if not isinstance(entry, Mapping) or "lot_id" not in entry:
                skipped.append(FrozenLotInfo("", "invalid_lot_entry"))
                continue
            lot_id = str(entry["lot_id"])
            record = self._wal.get_lot_record(lot_id)
            if record is None:
                skipped.append(FrozenLotInfo(lot_id, "lot_not_found"))
                continue
            if record.status != "FROZEN":
                skipped.append(FrozenLotInfo(lot_id, f"lot_status_{record.status.lower()}"))
                continue

            parsed, win, digest, hold = self._evaluate_recovery_evidence(lot_id, record.payload_digest, entry)
            if hold is not None:
                still_frozen.append(hold)
                continue
            assert parsed is not None and win is not None and digest is not None

            policy = self._wal.get_active_snapshot()
            _, _, _, shard_plan, candidate = self._execute_pipeline(lot_id, parsed, win, chunk_size, policy)
            verdict = self._gate.verify_commit_gate(candidate, shard_plan, self._wal.get_active_snapshot())
            if not verdict.allowed:
                still_frozen.append(FrozenLotInfo(lot_id, "commit_gate_rejected", verdict.reason))
                continue
            try:
                receipt = self._wal.restore_lot(
                    lot_id=lot_id,
                    payload_digest=digest,
                    policy_version=policy.policy_version,
                    expected_revision=policy.revision,
                    valid_samples=candidate.valid_samples,
                    quarantined_shards=shard_plan.quarantined_count,
                    downweighted_shards=shard_plan.downweighted_count,
                    gate_decision=verdict.decision,
                    weights_after=candidate.weights_after,
                    bias_after=candidate.bias_after,
                    step_increment=candidate.step_increment,
                )
            except OptimisticLockError as exc:
                still_frozen.append(FrozenLotInfo(lot_id, "revision_conflict_rollback_interleaved", str(exc)))
                continue
            except IdempotencyConflictError as exc:
                still_frozen.append(FrozenLotInfo(lot_id, "evidence_digest_mismatch", str(exc)))
                continue
            restored.append(
                RestoredLotInfo(
                    lot_id, receipt.revision, receipt.policy_version, candidate.valid_samples,
                    verdict.decision, receipt.weights, receipt.bias, receipt.step_count,
                )
            )

        final = self._wal.get_active_snapshot()
        rec_id = recovery_id or hashlib.sha256(
            f"recovery:{base_rev}:{','.join(sorted(r.lot_id for r in restored))}".encode("utf-8")
        ).hexdigest()[:16]
        return LotRecoveryReceipt(
            recovery_id=rec_id,
            base_revision=base_rev,
            active_revision=final.revision,
            restored_lots=tuple(restored),
            still_frozen_lots=tuple(still_frozen),
            skipped_lots=tuple(skipped),
            remaining_frozen_lots=self._wal.list_frozen_lots(),
            weights=final.weights,
            bias=final.bias,
            step_count=final.step_count,
        ).to_dict()

    def _execute_pipeline(
        self,
        lot_id: str,
        parsed: list[RodSensorReading],
        win: WindowSpec,
        chunk_size: int,
        policy: PolicySnapshot,
    ):
        """Run the deterministic ingest -> normalize -> aggregate -> gate -> accumulate chain.

        Normalization sorts samples by canonical key before slicing, so any input
        arrival order (including shuffled recovery evidence) yields bit-identical
        micro-batch splits and the same curve update as a full-batch recompute.
        """
        ingested = self._ingestor.ingest_and_slice(
            lot_id,
            parsed,
            win,
            batch_size=chunk_size,
            pad_to_batch=True,
        )
        norm_batch = self._normalizer.normalize_slices(lot_id, ingested.slices, policy)
        agg = self._aggregator.aggregate_batch(lot_id, norm_batch.samples, policy)
        shard_plan = self._gate.evaluate_shards(agg, policy)

        state = self._accumulator.init_state(policy)
        for idx in range(0, len(norm_batch.samples), chunk_size):
            chunk = norm_batch.samples[idx : idx + chunk_size]
            state = self._accumulator.accumulate_micro_batch(
                state,
                chunk,
                policy,
                shard_factors=shard_plan.shard_factors,
            )
        candidate = self._accumulator.finalize_lot(lot_id, state, policy)
        return ingested, norm_batch, agg, shard_plan, candidate

    def process_lot(
        self,
        lot_id: str,
        readings: Iterable[RodSensorReading | Mapping[str, object]],
        window: WindowSpec | Mapping[str, int],
        *,
        idempotency_key: str | None = None,
        expected_revision: int | None = None,
        batch_size: int | None = None,
    ) -> dict[str, object]:
        win = (
            window
            if isinstance(window, WindowSpec)
            else WindowSpec(
                window_start_ms=int(window["window_start_ms"]),
                window_end_ms=int(window["window_end_ms"]),
                late_grace_ms=int(window.get("late_grace_ms", 0)),
            )
        )
        parsed = [parse_reading(r) for r in readings]
        digest = _compute_payload_digest(lot_id, win, parsed)
        idem_key = idempotency_key or f"{lot_id}:{digest[:16]}"
        policy = self._wal.get_active_snapshot()
        exp_rev = policy.revision if expected_revision is None else int(expected_revision)

        chunk_size = batch_size or self._micro_batch_size
        ingested, norm_batch, agg, shard_plan, candidate = self._execute_pipeline(
            lot_id, parsed, win, chunk_size, policy
        )
        verdict = self._gate.verify_commit_gate(candidate, shard_plan, self._wal.get_active_snapshot())
        if not verdict.allowed:
            raise PolicyVersionMismatchError(f"Commit gate rejected lot {lot_id}: {verdict.reason}")

        receipt = self._wal.commit_lot(
            lot_id=lot_id,
            idempotency_key=idem_key,
            payload_digest=digest,
            policy_version=policy.policy_version,
            expected_revision=exp_rev,
            valid_samples=candidate.valid_samples,
            quarantined_shards=shard_plan.quarantined_count,
            downweighted_shards=shard_plan.downweighted_count,
            gate_decision=verdict.decision,
            weights_after=candidate.weights_after,
            bias_after=candidate.bias_after,
            step_increment=candidate.step_increment,
        )
        return {
            "lot_id": receipt.lot_id,
            "status": receipt.status,
            "deduplicated": receipt.deduplicated,
            "revision": receipt.revision,
            "policy_version": receipt.policy_version,
            "weights": list(receipt.weights),
            "bias": receipt.bias,
            "step_count": receipt.step_count,
            "gate": verdict.to_dict(),
            "reject_stats": ingested.reject_stats.to_dict(),
            "isolation": norm_batch.isolation.to_dict(),
            "global_mean_rate": agg.global_mean_rate,
            "shard_assessments": [a.to_dict() for a in shard_plan.assessments],
        }

    def run_demo(self) -> dict[str, object]:
        readings_a, win_a = generate_synthetic_readings(40, seed=11, include_faults=True)
        res_a = self.process_lot("LOT-DEMO-A", readings_a, win_a, idempotency_key="demo-a-1")
        replay_a = self.process_lot(
            "LOT-DEMO-A",
            readings_a,
            win_a,
            idempotency_key="demo-a-1",
            expected_revision=1,
        )
        readings_b, win_b = generate_synthetic_readings(30, seed=22, include_faults=False)
        res_b = self.process_lot("LOT-DEMO-B", readings_b, win_b, idempotency_key="demo-b-1")
        rollback = self.rollback_policy(target_revision=res_a["revision"], reason="demo_rollback_check")
        parity = self._bench_suite.verify_five_way_parity("LOT-DEMO-PARITY", readings_a, win_a)
        return {
            "demo_lot_a": res_a,
            "idempotent_replay_deduplicated": replay_a["deduplicated"],
            "demo_lot_b": res_b,
            "rollback_frozen_lots": list(rollback.frozen_lots),
            "active_after_rollback": rollback.snapshot.to_dict(),
            "five_way_parity": parity.to_dict(),
        }

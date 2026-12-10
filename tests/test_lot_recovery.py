import random
import unittest

from poly_cvd_deposit.belljar_lot_in import RodSensorReading, WindowSpec
from poly_cvd_deposit.coordinator import PolyCvdCoordinator
from poly_cvd_deposit.rod_bench_replay.service import generate_synthetic_readings

TOL = 1e-11
BASE_TS = 1_700_000_000_000


def _window_dict(win: WindowSpec) -> dict[str, int]:
    return {
        "window_start_ms": win.window_start_ms,
        "window_end_ms": win.window_end_ms,
        "late_grace_ms": win.late_grace_ms,
    }


def _make_readings(prefix: str, count: int, tcs_h2: float) -> tuple[list[RodSensorReading], WindowSpec]:
    readings = [
        RodSensorReading(
            f"{prefix}-{idx:04d}",
            f"BJ-0{(idx % 2) + 1}",
            f"ROD-{(idx % 6) + 1:02d}",
            BASE_TS + idx * 250,
            tcs_h2 + (0.005 * (idx % 3)),
            1080.0 + (idx % 5),
            1.45 + 0.01 * (idx % 4),
            450.0 + (idx % 3),
            11.0 + 0.1 * (idx % 7),
            1.0,
            False,
        )
        for idx in range(count)
    ]
    return readings, WindowSpec(BASE_TS, BASE_TS + count * 250 + 1000, late_grace_ms=5000)


class TestLotRecoveryPipeline(unittest.TestCase):
    def setUp(self) -> None:
        self.coord = PolyCvdCoordinator(":memory:")
        self.addCleanup(self.coord.close)
        self.inc_readings, self.inc_win = generate_synthetic_readings(30, seed=501, include_faults=False)
        self.b_readings, self.b_win = generate_synthetic_readings(40, seed=502, include_faults=False)
        self.c_readings, self.c_win = generate_synthetic_readings(35, seed=503, include_faults=False)
        self.coord.process_lot("LOT-INC", self.inc_readings, self.inc_win, idempotency_key="inc-1")
        self.coord.process_lot("LOT-B", self.b_readings, self.b_win, idempotency_key="b-1")
        self.coord.process_lot("LOT-C", self.c_readings, self.c_win, idempotency_key="c-1")
        self.retract = self.coord.retract_lot("LOT-INC", reason="feed_ratio_miscalibration")

    def test_retraction_freezes_collateral_lots_and_rolls_curve_back(self) -> None:
        self.assertEqual(set(self.retract.frozen_lots), {"LOT-B", "LOT-C"})
        self.assertEqual(self.retract.snapshot.weights, (0.42, 0.31, -0.18, 0.14))
        self.assertEqual(self.retract.snapshot.step_count, 0)
        commits = {c.lot_id: c.status for c in self.coord.wal.list_commits()}
        self.assertEqual(commits["LOT-B"], "FROZEN")
        self.assertEqual(commits["LOT-C"], "FROZEN")

    def test_selective_recovery_matches_full_recompute(self) -> None:
        receipt = self.coord.recover_frozen_lots(
            [
                {"lot_id": "LOT-B", "window": _window_dict(self.b_win), "readings": self.b_readings},
                {"lot_id": "LOT-C", "window": _window_dict(self.c_win), "readings": self.c_readings},
            ]
        )
        self.assertEqual([r["lot_id"] for r in receipt["restored_lots"]], ["LOT-B", "LOT-C"])
        self.assertEqual(receipt["still_frozen_lots"], [])
        self.assertEqual(receipt["remaining_frozen_lots"], [])

        reference = PolyCvdCoordinator(":memory:")
        self.addCleanup(reference.close)
        ref_b = reference.process_lot("LOT-B", self.b_readings, self.b_win, idempotency_key="b-1")
        ref_c = reference.process_lot("LOT-C", self.c_readings, self.c_win, idempotency_key="c-1")

        restored_b, restored_c = receipt["restored_lots"]
        for got, want in zip(restored_b["weights"], ref_b["weights"]):
            self.assertAlmostEqual(got, want, delta=TOL)
        for got, want in zip(restored_c["weights"], ref_c["weights"]):
            self.assertAlmostEqual(got, want, delta=TOL)

        final = self.coord.get_state()["active_policy"]
        ref_final = reference.get_state()["active_policy"]
        for got, want in zip(final["weights"], ref_final["weights"]):
            self.assertAlmostEqual(got, want, delta=TOL)
        self.assertAlmostEqual(final["bias"], ref_final["bias"], delta=TOL)
        self.assertEqual(final["step_count"], ref_final["step_count"])
        commits = {c.lot_id: c.status for c in self.coord.wal.list_commits()}
        self.assertEqual(commits["LOT-B"], "COMMITTED")
        self.assertEqual(commits["LOT-C"], "COMMITTED")

    def test_shuffled_evidence_reproduces_ordered_recovery_curve(self) -> None:
        shuffled = list(self.b_readings)
        random.Random(99).shuffle(shuffled)
        receipt = self.coord.recover_frozen_lots(
            [{"lot_id": "LOT-B", "window": _window_dict(self.b_win), "readings": shuffled}]
        )
        self.assertEqual([r["lot_id"] for r in receipt["restored_lots"]], ["LOT-B"])

        ordered = PolyCvdCoordinator(":memory:")
        self.addCleanup(ordered.close)
        ordered.process_lot("LOT-INC", self.inc_readings, self.inc_win, idempotency_key="inc-1")
        ordered.process_lot("LOT-B", self.b_readings, self.b_win, idempotency_key="b-1")
        ordered.retract_lot("LOT-INC", reason="feed_ratio_miscalibration")
        ref = ordered.recover_frozen_lots(
            [{"lot_id": "LOT-B", "window": _window_dict(self.b_win), "readings": self.b_readings}]
        )
        got_w = receipt["restored_lots"][0]["weights"]
        want_w = ref["restored_lots"][0]["weights"]
        for got, want in zip(got_w, want_w):
            self.assertAlmostEqual(got, want, delta=TOL)
        self.assertAlmostEqual(
            receipt["restored_lots"][0]["bias"], ref["restored_lots"][0]["bias"], delta=TOL
        )

    def test_miscalibrated_and_missing_evidence_lots_stay_frozen_on_receipt(self) -> None:
        inc2_readings, inc2_win = _make_readings("INC2", 24, tcs_h2=0.20)
        bad_readings, bad_win = _make_readings("BAD", 24, tcs_h2=0.52)
        ok_readings, ok_win = _make_readings("OK", 24, tcs_h2=0.20)
        self.coord.process_lot("LOT-INC2", inc2_readings, inc2_win, idempotency_key="inc2-1")
        self.coord.process_lot("LOT-BAD", bad_readings, bad_win, idempotency_key="bad-1")
        self.coord.process_lot("LOT-OK", ok_readings, ok_win, idempotency_key="ok-1")
        self.coord.retract_lot("LOT-INC2", reason="second_incident")

        tampered = [
            RodSensorReading(
                r.reading_id, r.furnace_id, r.rod_slot, r.timestamp_ms, r.tcs_h2_ratio,
                r.rod_temp_c, r.current_density, r.chamber_kpa, r.deposit_rate_um_hr + 0.5,
                r.sample_weight, r.is_padding,
            )
            for r in self.c_readings
        ]
        receipt = self.coord.recover_frozen_lots(
            [
                {"lot_id": "LOT-BAD", "window": _window_dict(bad_win), "readings": bad_readings},
                {"lot_id": "LOT-OK", "window": _window_dict(ok_win), "readings": ok_readings},
                {"lot_id": "LOT-B"},
                {"lot_id": "LOT-C", "window": _window_dict(self.c_win), "readings": tampered},
            ]
        )
        self.assertEqual([r["lot_id"] for r in receipt["restored_lots"]], ["LOT-OK"])
        holds = {f["lot_id"]: f["reason"] for f in receipt["still_frozen_lots"]}
        self.assertEqual(holds["LOT-BAD"], "feed_ratio_out_of_calibration")
        self.assertEqual(holds["LOT-B"], "no_evidence_submitted")
        self.assertEqual(holds["LOT-C"], "evidence_digest_mismatch")
        bad_detail = next(f for f in receipt["still_frozen_lots"] if f["lot_id"] == "LOT-BAD")
        self.assertIn("outside [0.1, 0.3]", bad_detail["detail"])
        self.assertEqual(
            set(receipt["remaining_frozen_lots"]), {"LOT-B", "LOT-C", "LOT-BAD"}
        )
        commits = {c.lot_id: c.status for c in self.coord.wal.list_commits()}
        self.assertEqual(commits["LOT-BAD"], "FROZEN")
        self.assertEqual(commits["LOT-OK"], "COMMITTED")

    def test_skipped_lots_cover_unknown_and_non_frozen_entries(self) -> None:
        receipt = self.coord.recover_frozen_lots(
            [
                {"lot_id": "LOT-GHOST", "window": _window_dict(self.b_win), "readings": self.b_readings},
                {"lot_id": "LOT-INC", "window": _window_dict(self.inc_win), "readings": self.inc_readings},
                {"lot_id": "LOT-B", "window": _window_dict(self.b_win), "readings": self.b_readings},
                {"lot_id": "LOT-B", "window": _window_dict(self.b_win), "readings": self.b_readings},
            ]
        )
        self.assertEqual([r["lot_id"] for r in receipt["restored_lots"]], ["LOT-B"])
        skipped = [s["reason"] for s in receipt["skipped_lots"]]
        self.assertEqual(skipped, ["lot_not_found", "lot_status_retracted", "lot_status_committed"])

    def test_concurrent_rollback_blocks_stale_restore(self) -> None:
        orig_restore = self.coord.wal.restore_lot
        calls = {"n": 0}

        def interleaved_restore(**kwargs):
            calls["n"] += 1
            if calls["n"] == 2:
                current = self.coord.wal.get_active_snapshot().revision
                self.coord.wal.rollback_to_revision(current, reason="concurrent_rollback")
            return orig_restore(**kwargs)

        self.coord.wal.restore_lot = interleaved_restore  # type: ignore[method-assign]
        try:
            receipt = self.coord.recover_frozen_lots(
                [
                    {"lot_id": "LOT-B", "window": _window_dict(self.b_win), "readings": self.b_readings},
                    {"lot_id": "LOT-C", "window": _window_dict(self.c_win), "readings": self.c_readings},
                ]
            )
        finally:
            self.coord.wal.restore_lot = orig_restore  # type: ignore[method-assign]

        self.assertEqual([r["lot_id"] for r in receipt["restored_lots"]], ["LOT-B"])
        holds = {f["lot_id"]: f["reason"] for f in receipt["still_frozen_lots"]}
        self.assertEqual(holds["LOT-C"], "revision_conflict_rollback_interleaved")

        commits = {c.lot_id: c.status for c in self.coord.wal.list_commits()}
        self.assertEqual(commits["LOT-B"], "COMMITTED")
        self.assertEqual(commits["LOT-C"], "FROZEN")
        final = self.coord.wal.get_active_snapshot()
        restored_b = receipt["restored_lots"][0]
        for got, want in zip(final.weights, restored_b["weights"]):
            self.assertAlmostEqual(got, want, delta=TOL)
        self.assertEqual(final.step_count, restored_b["step_count"])

    def test_stale_recovery_request_revision_rejected(self) -> None:
        stale_revision = self.coord.wal.get_active_snapshot().revision - 1
        with self.assertRaises(Exception) as ctx:
            self.coord.recover_frozen_lots(
                [{"lot_id": "LOT-B", "window": _window_dict(self.b_win), "readings": self.b_readings}],
                expected_revision=stale_revision,
            )
        self.assertIn("revision", str(ctx.exception).lower())
        commits = {c.lot_id: c.status for c in self.coord.wal.list_commits()}
        self.assertEqual(commits["LOT-B"], "FROZEN")


if __name__ == "__main__":
    unittest.main()

import json
import threading
import unittest
import urllib.request

from poly_cvd_deposit.coordinator import PolyCvdCoordinator
from poly_cvd_deposit.http_api import create_server, dispatch_request


def _sample_payload(lot_id: str, idem_key: str, expected_rev: int = 1) -> bytes:
    return json.dumps(_sample_body(lot_id, idem_key, expected_rev)).encode("utf-8")


def _sample_body(lot_id: str, idem_key: str, expected_rev: int = 1) -> dict:
    return {
        "lot_id": lot_id,
        "idempotency_key": idem_key,
        "expected_revision": expected_rev,
        "window": {
            "window_start_ms": 1000,
            "window_end_ms": 5000,
            "late_grace_ms": 200,
        },
        "readings": [
            {
                "reading_id": f"R-{i}",
                "furnace_id": f"BJ-0{(i % 3) + 1}",
                "rod_slot": f"ROD-0{(i % 4) + 1}",
                "timestamp_ms": 1200 + i * 100,
                "tcs_h2_ratio": 0.16 + 0.01 * i,
                "rod_temp_c": 1075.0 + i,
                "current_density": 1.4 + 0.02 * i,
                "chamber_kpa": 448.0 + i,
                "deposit_rate_um_hr": 11.0 + 0.25 * i,
            }
            for i in range(6)
        ],
    }


class TestPipelineHttp(unittest.TestCase):
    def test_healthz_and_routes_dispatch(self) -> None:
        coord = PolyCvdCoordinator(":memory:")
        try:
            code, health = dispatch_request(coord, "GET", "/healthz")
            self.assertEqual(code, 200)
            self.assertEqual(health["status"], "ok")

            code_r, routes = dispatch_request(coord, "GET", "/routes")
            self.assertEqual(code_r, 200)
            paths = {r["path"] for r in routes["routes"]}
            self.assertIn("/api/v1/cvd/batches", paths)
            self.assertIn("/api/v1/cvd/policies/rollback", paths)
            self.assertIn("/api/v1/cvd/lots/recover", paths)
        finally:
            coord.close()

    def test_post_batch_updates_state_and_idempotent_replay(self) -> None:
        coord = PolyCvdCoordinator(":memory:")
        try:
            payload = _sample_payload("LOT-HTTP-1", "idem-http-1", expected_rev=1)
            code1, res1 = dispatch_request(coord, "POST", "/api/v1/cvd/batches", payload)
            self.assertEqual(code1, 200)
            self.assertFalse(res1["deduplicated"])
            self.assertEqual(res1["revision"], 2)

            code2, res2 = dispatch_request(coord, "POST", "/api/v1/cvd/batches", payload)
            self.assertEqual(code2, 200)
            self.assertTrue(res2["deduplicated"])

            code_s, state = dispatch_request(coord, "GET", "/api/v1/cvd/state")
            self.assertEqual(code_s, 200)
            self.assertEqual(state["active_policy"]["revision"], 2)
        finally:
            coord.close()

    def test_post_batch_stale_revision_returns_409(self) -> None:
        coord = PolyCvdCoordinator(":memory:")
        try:
            dispatch_request(coord, "POST", "/api/v1/cvd/batches", _sample_payload("LOT-1", "k1", 1))
            code, err = dispatch_request(coord, "POST", "/api/v1/cvd/batches", _sample_payload("LOT-2", "k2", 1))
            self.assertEqual(code, 409)
            self.assertEqual(err["error"], "conflict")
        finally:
            coord.close()

    def test_rollback_endpoint_freezes_lots_and_missing_returns_404(self) -> None:
        coord = PolyCvdCoordinator(":memory:")
        try:
            dispatch_request(coord, "POST", "/api/v1/cvd/batches", _sample_payload("LOT-A", "ka", 1))
            dispatch_request(coord, "POST", "/api/v1/cvd/batches", _sample_payload("LOT-B", "kb", 2))

            rb_body = json.dumps({"target_revision": 2, "reason": "http_revert"}).encode("utf-8")
            code, rb = dispatch_request(coord, "POST", "/api/v1/cvd/policies/rollback", rb_body)
            self.assertEqual(code, 200)
            self.assertEqual(rb["frozen_lots"], ["LOT-B"])

            code_aud, audit = dispatch_request(coord, "GET", "/api/v1/cvd/audit")
            self.assertEqual(code_aud, 200)
            self.assertTrue(len(audit["audit_entries"]) >= 3)

            miss_body = json.dumps({"target_revision": 999}).encode("utf-8")
            code_miss, _ = dispatch_request(coord, "POST", "/api/v1/cvd/policies/rollback", miss_body)
            self.assertEqual(code_miss, 404)
        finally:
            coord.close()

    def test_lot_recovery_endpoint_restores_and_reports(self) -> None:
        coord = PolyCvdCoordinator(":memory:")
        try:
            body_a = _sample_body("LOT-A", "ka", 1)
            body_b = _sample_body("LOT-B", "kb", 2)
            body_b["readings"] = [
                {**r, "reading_id": f"RB-{r['reading_id']}", "deposit_rate_um_hr": r["deposit_rate_um_hr"] + 0.4}
                for r in body_b["readings"]
            ]
            dispatch_request(coord, "POST", "/api/v1/cvd/batches", json.dumps(body_a).encode("utf-8"))
            dispatch_request(coord, "POST", "/api/v1/cvd/batches", json.dumps(body_b).encode("utf-8"))
            coord.retract_lot("LOT-A", reason="feed_ratio_miscalibration")

            recover_body = json.dumps(
                {
                    "lots": [
                        {"lot_id": "LOT-B", "window": body_b["window"], "readings": body_b["readings"]},
                        {"lot_id": "LOT-GHOST", "window": body_b["window"], "readings": body_b["readings"]},
                    ]
                }
            ).encode("utf-8")
            code, receipt = dispatch_request(coord, "POST", "/api/v1/cvd/lots/recover", recover_body)
            self.assertEqual(code, 200)
            self.assertEqual([r["lot_id"] for r in receipt["restored_lots"]], ["LOT-B"])
            self.assertEqual(receipt["still_frozen_lots"], [])
            self.assertEqual([s["reason"] for s in receipt["skipped_lots"]], ["lot_not_found"])
            self.assertEqual(receipt["remaining_frozen_lots"], [])

            code_state, state = dispatch_request(coord, "GET", "/api/v1/cvd/state")
            self.assertEqual(code_state, 200)
            self.assertEqual(state["active_policy"]["revision"], receipt["active_revision"])

            code_bad, err_bad = dispatch_request(coord, "POST", "/api/v1/cvd/lots/recover", b"{}")
            self.assertEqual(code_bad, 400)
            self.assertEqual(err_bad["error"], "bad_request")

            stale_body = json.dumps(
                {
                    "expected_revision": 1,
                    "lots": [{"lot_id": "LOT-B", "window": body_b["window"], "readings": body_b["readings"]}],
                }
            ).encode("utf-8")
            code_stale, err_stale = dispatch_request(coord, "POST", "/api/v1/cvd/lots/recover", stale_body)
            self.assertEqual(code_stale, 409)
            self.assertEqual(err_stale["error"], "conflict")
        finally:
            coord.close()

    def test_unknown_route_returns_404(self) -> None:
        coord = PolyCvdCoordinator(":memory:")
        try:
            code, body = dispatch_request(coord, "GET", "/api/v1/cvd/unknown")
            self.assertEqual(code, 404)
            self.assertEqual(body["error"], "not_found")
        finally:
            coord.close()

    def test_ephemeral_port_http_smoke(self) -> None:
        coord = PolyCvdCoordinator(":memory:")
        server = create_server(coord, host="127.0.0.1", port=0)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/healthz", timeout=2) as resp:
                self.assertEqual(resp.status, 200)
                data = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(data["status"], "ok")
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)
            coord.close()


if __name__ == "__main__":
    unittest.main()

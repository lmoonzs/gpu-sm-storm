#!/usr/bin/env python3
"""Offline unit tests for gpu_sm_storm_report Xid and verdict parsing."""

import unittest

from gpu_sm_storm_report import (
    evaluate_verdict,
    format_text_report,
    parse_probe_json_lines,
    parse_xid_lines,
)


SAMPLE_XID_LOG = """
2026-12-10T00:21:27+08:00 host kernel: NVRM: Xid (PCI:0000:01:00): 13, Graphics SM Warp Exception on (GPC 4, TPC 7, SM 1): Misaligned PC
2026-12-10T00:21:27+08:00 host kernel: NVRM: Xid (PCI:0000:01:00): 43, pid=12345, name=gpu-sm-storm, channel 0x00000005
2026-12-10T00:22:18+08:00 host kernel: NVRM: Xid (PCI:0000:01:00): 31, pid=12346, name=gpu-sm-storm, intr 00000000. MMU Fault: ENGINE GRAPHICS GPC4 GPCCLIENT_T1_15 faulted @ 0x100_6872d000. Fault is of type FAULT_PDE ACCESS_TYPE_VIRT_WRITE
"""


class ReportParserTests(unittest.TestCase):
    def test_parse_xid_13_and_31(self) -> None:
        events = parse_xid_lines(SAMPLE_XID_LOG)
        self.assertEqual(len(events), 3)
        self.assertEqual(events[0]["xid"], 13)
        self.assertEqual(events[0]["sm_location"], "GPC 4, TPC 7, SM 1")
        self.assertEqual(events[0]["sm_exception"], "Misaligned PC")
        self.assertEqual(events[1]["xid"], 43)
        self.assertEqual(events[2]["xid"], 31)
        self.assertEqual(events[2]["mmu_client"], "GPC4 GPCCLIENT_T1_15")
        self.assertEqual(events[2]["fault_address"], "0x100_6872d000")

    def test_pass_verdict(self) -> None:
        stdout = "\n".join(
            [
                '{"kind":"device","device":0,"name":"Test GPU"}',
                '{"kind":"vram_scan","mode":"vram","tested_bytes":1073741824,"patterns":5,"seconds":0.2,"cuda_error":0,"bit_mismatches":0,"status":"PASS"}',
                '{"kind":"sm_test","mode":"storm","streams":8,"loops":40,"seconds":1.5,"cuda_error":0,"sdc_mismatches":0,"status":"PASS"}',
            ]
        )
        recs = parse_probe_json_lines(stdout)
        verdict = evaluate_verdict(0, recs, [])
        self.assertEqual(verdict["verdict"], "PASS")
        self.assertEqual(verdict["xid_count"], 0)

    def test_fail_on_xid_or_sdc(self) -> None:
        stdout = (
            '{"kind":"sm_test","mode":"storm","streams":8,"loops":40,"seconds":0.9,'
            '"cuda_error":0,"sdc_mismatches":1,"first_smid":87,"expected":"0x12345678",'
            '"observed":"0x12345679","status":"SDC_FAIL"}\n'
        )
        recs = parse_probe_json_lines(stdout)
        events = parse_xid_lines(SAMPLE_XID_LOG)
        verdict = evaluate_verdict(10, recs, events)
        self.assertEqual(verdict["verdict"], "FAIL")
        self.assertEqual(verdict["faulting_sm_locations"], ["GPC 4, TPC 7, SM 1"])
        self.assertEqual(verdict["sdc_hits"][0]["first_smid"], 87)

        rendered = format_text_report(
            {
                "started_at": "2026-12-10T00:00:00+08:00",
                "finished_at": "2026-12-10T00:00:02+08:00",
                "command": ["./gpu-sm-storm", "--mode", "storm"],
                "gpu_info": {"name": "Test GPU"},
                "telemetry": {"samples": 2, "avg_power_w": 120.0, "max_power_w": 180.0, "max_temp_c": 45},
                "probe_results": recs,
                "xid_events": events,
                "verdict": verdict,
            }
        )
        self.assertIn("VERDICT: FAIL", rendered)
        self.assertIn("GPC 4, TPC 7, SM 1", rendered)

    def test_parse_windows_nvlddmkm_events(self) -> None:
        win_log = (
            "WIN_EVENT | nvlddmkm | 153 | The description for Event ID 153 from source nvlddmkm cannot be found. Error occurred on GPUID: 100\n"
            "WIN_EVENT | Display | 4101 | Display driver nvlddmkm stopped responding and has successfully recovered.\n"
        )
        events = parse_xid_lines(win_log)
        self.assertEqual(len(events), 2)
        self.assertEqual(events[0]["provider"], "nvlddmkm")
        self.assertEqual(events[0]["event_id"], 153)
        self.assertEqual(events[1]["provider"], "Display")
        self.assertEqual(events[1]["event_id"], 4101)
        verdict = evaluate_verdict(1, [], events)
        self.assertEqual(verdict["verdict"], "FAIL")
        self.assertEqual(verdict["xid_count"], 2)


if __name__ == "__main__":
    unittest.main()

#!/usr/bin/env python3
"""Run gpu-sm-storm with live telemetry and kernel Xid correlation to produce an RMA-ready report."""

import argparse
import datetime
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional


XID_CODE_RE = re.compile(r"NVRM:\s+Xid\s+\(PCI:([^)]+)\):\s+(\d+),\s*(.*)")
SM_COORD_RE = re.compile(r"\(GPC\s+(\d+),\s*TPC\s+(\d+),\s*SM\s+(\d+)\):\s*(.+)")
MMU_CLIENT_RE = re.compile(
    r"MMU Fault:\s+ENGINE\s+(\S+)\s+(GPC\d+\s+\S+|\S+)\s+faulted\s+@\s+(\S+)\.\s*(.*)"
)


WIN_EVENT_RE = re.compile(r"^WIN_EVENT\s+\|\s*(\S+)\s+\|\s*(\d+)\s+\|\s*(.*)$")


def parse_windows_gpu_events(raw_text: str) -> List[Dict[str, Any]]:
    """Parse nvlddmkm / Display TDR events captured from Windows System Event Log."""
    events: List[Dict[str, Any]] = []
    for line in raw_text.splitlines():
        match = WIN_EVENT_RE.match(line.strip())
        if not match:
            continue
        provider = match.group(1).strip()
        event_id = int(match.group(2))
        message = match.group(3).strip()
        events.append(
            {
                "provider": provider,
                "event_id": event_id,
                "xid": event_id if provider.lower() == "nvlddmkm" and event_id in (13, 14, 31, 43, 153) else None,
                "detail": message,
                "raw": f"{provider} EventID={event_id}: {message}",
            }
        )
    return events


def parse_xid_lines(raw_text: str) -> List[Dict[str, Any]]:
    """Extract structured NVRM Xid or Windows nvlddmkm records from kernel/event logs."""
    if "WIN_EVENT |" in raw_text:
        return parse_windows_gpu_events(raw_text)
    events: List[Dict[str, Any]] = []
    for line in raw_text.splitlines():
        if "NVRM: Xid" not in line:
            continue
        match = XID_CODE_RE.search(line)
        if not match:
            events.append({"raw": line.strip(), "xid": None})
            continue
        pci_id = match.group(1).strip()
        xid_code = int(match.group(2))
        detail = match.group(3).strip()
        record: Dict[str, Any] = {
            "pci": pci_id,
            "xid": xid_code,
            "detail": detail,
            "raw": line.strip(),
        }
        sm_match = SM_COORD_RE.search(detail)
        if sm_match:
            record["gpc"] = int(sm_match.group(1))
            record["tpc"] = int(sm_match.group(2))
            record["sm"] = int(sm_match.group(3))
            record["sm_exception"] = sm_match.group(4).strip()
            record["sm_location"] = (
                f"GPC {record['gpc']}, TPC {record['tpc']}, SM {record['sm']}"
            )
        mmu_match = MMU_CLIENT_RE.search(detail)
        if mmu_match:
            record["engine"] = mmu_match.group(1).strip()
            record["mmu_client"] = mmu_match.group(2).strip()
            record["fault_address"] = mmu_match.group(3).strip()
            record["fault_type"] = mmu_match.group(4).strip()
        events.append(record)
    return events


def parse_probe_json_lines(stdout_text: str) -> List[Dict[str, Any]]:
    """Parse JSON-lines emitted by `gpu-sm-storm --json`."""
    records: List[Dict[str, Any]] = []
    for line in stdout_text.splitlines():
        stripped = line.strip()
        if not stripped.startswith("{"):
            continue
        try:
            obj = json.loads(stripped)
            if isinstance(obj, dict) and "kind" in obj:
                records.append(obj)
        except json.JSONDecodeError:
            continue
    return records


def evaluate_verdict(
    returncode: int,
    probe_records: List[Dict[str, Any]],
    xid_events: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """Compute overall PASS/FAIL verdict and RMA localization summary."""
    failed_modes: List[str] = []
    sdc_hits: List[Dict[str, Any]] = []
    cuda_errors: List[Dict[str, Any]] = []

    for rec in probe_records:
        kind = rec.get("kind")
        if kind not in ("sm_test", "vram_scan"):
            continue
        status = rec.get("status", "UNKNOWN")
        if status != "PASS":
            failed_modes.append(str(rec.get("mode", kind)))
        if int(rec.get("cuda_error", 0)) != 0:
            cuda_errors.append(
                {
                    "mode": rec.get("mode"),
                    "cuda_error": rec.get("cuda_error"),
                }
            )
        mismatch_key = "bit_mismatches" if kind == "vram_scan" else "sdc_mismatches"
        if int(rec.get(mismatch_key, 0)) > 0:
            sdc_hits.append(
                {
                    "mode": rec.get("mode"),
                    "mismatches": rec.get(mismatch_key),
                    "first_smid": rec.get("first_smid"),
                    "expected": rec.get("expected"),
                    "observed": rec.get("observed"),
                }
            )

    sm_locations = sorted(
        {ev["sm_location"] for ev in xid_events if "sm_location" in ev}
    )
    mmu_clients = sorted(
        {ev["mmu_client"] for ev in xid_events if "mmu_client" in ev}
    )
    xid_codes = sorted({ev["xid"] for ev in xid_events if ev.get("xid") is not None})

    passed = (
        returncode == 0
        and len(failed_modes) == 0
        and len(sdc_hits) == 0
        and len(cuda_errors) == 0
        and len(xid_events) == 0
        and any(r.get("kind") in ("sm_test", "vram_scan") for r in probe_records)
    )

    return {
        "verdict": "PASS" if passed else "FAIL",
        "returncode": returncode,
        "failed_modes": failed_modes,
        "cuda_errors": cuda_errors,
        "sdc_hits": sdc_hits,
        "xid_count": len(xid_events),
        "xid_codes": xid_codes,
        "faulting_sm_locations": sm_locations,
        "faulting_mmu_clients": mmu_clients,
    }


def query_gpu_identity(device: int) -> Dict[str, str]:
    """Query static GPU metadata via nvidia-smi when available."""
    fields = [
        "name",
        "uuid",
        "vbios_version",
        "driver_version",
        "pci.bus_id",
        "pci.sub_device_id",
        "power.limit",
        "power.default_limit",
        "clocks.max.gr",
        "temperature.gpu",
    ]
    if not shutil.which("nvidia-smi"):
        return {}
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "-i",
                str(device),
                f"--query-gpu={','.join(fields)}",
                "--format=csv,noheader",
            ],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=10,
        ).strip()
    except (subprocess.SubprocessError, OSError):
        return {}
    parts = [p.strip() for p in out.split(",")]
    if len(parts) != len(fields):
        return {"raw": out}
    return dict(zip(fields, parts))


def read_kernel_xids_since(since_epoch: float) -> str:
    """Read Linux NVRM Xid logs or Windows nvlddmkm/Display System Event Log entries."""
    system = platform.system()
    if system == "Windows":
        ps = shutil.which("pwsh") or shutil.which("powershell")
        if not ps:
            return ""
        since_iso = datetime.datetime.fromtimestamp(since_epoch).strftime("%Y-%m-%dT%H:%M:%S")
        script = (
            f"$t = [datetime]::Parse('{since_iso}'); "
            "try { Get-WinEvent -FilterHashtable @{LogName='System'; ProviderName=@('nvlddmkm','Display'); StartTime=$t} "
            "-ErrorAction Stop | ForEach-Object { "
            "$msg = ($_.Message -replace '\\r?\\n',' ').Trim(); "
            "Write-Output ('WIN_EVENT | ' + $_.ProviderName + ' | ' + $_.Id + ' | ' + $msg) } } catch { }"
        )
        try:
            return subprocess.check_output(
                [ps, "-NoProfile", "-Command", script],
                text=True,
                stderr=subprocess.DEVNULL,
                timeout=15,
            )
        except (subprocess.SubprocessError, OSError):
            return ""
    if system != "Linux":
        return ""
    if shutil.which("journalctl"):
        try:
            return subprocess.check_output(
                [
                    "journalctl",
                    "-k",
                    "--since",
                    f"@{int(since_epoch)}",
                    "--no-pager",
                    "-o",
                    "short-iso",
                ],
                text=True,
                stderr=subprocess.DEVNULL,
                timeout=15,
            )
        except (subprocess.SubprocessError, OSError):
            pass
    if shutil.which("dmesg"):
        try:
            return subprocess.check_output(
                ["dmesg", "-T"],
                text=True,
                stderr=subprocess.DEVNULL,
                timeout=15,
            )
        except (subprocess.SubprocessError, OSError):
            pass
    return ""


def format_text_report(report: Dict[str, Any]) -> str:
    """Format a clean RMA-ready text summary."""
    lines: List[str] = []
    verdict = report["verdict"]
    gpu = report.get("gpu_info", {})
    tel = report.get("telemetry", {})
    lines.append("=" * 72)
    lines.append(f"gpu-sm-storm Hardware Diagnostic Report | VERDICT: {verdict['verdict']}")
    lines.append("=" * 72)
    lines.append(f"Timestamp    : {report['started_at']} -> {report['finished_at']}")
    lines.append(f"Command      : {' '.join(report['command'])}")
    if gpu:
        lines.append(
            f"GPU          : {gpu.get('name', 'N/A')} (PCI {gpu.get('pci.bus_id', 'N/A')})"
        )
        lines.append(
            f"VBIOS/Driver : {gpu.get('vbios_version', 'N/A')} / {gpu.get('driver_version', 'N/A')} "
            f"| SubDev {gpu.get('pci.sub_device_id', 'N/A')}"
        )
        lines.append(
            f"Limits       : Power {gpu.get('power.limit', 'N/A')} (default {gpu.get('power.default_limit', 'N/A')}) "
            f"| Max Boost {gpu.get('clocks.max.gr', 'N/A')}"
        )
    if tel.get("samples", 0) > 0:
        lines.append(
            f"Telemetry    : Power avg={tel['avg_power_w']}W peak={tel['max_power_w']}W "
            f"| Temp peak={tel['max_temp_c']}C ({tel['samples']} samples)"
        )
    lines.append("-" * 72)
    for rec in report.get("probe_results", []):
        kind = rec.get("kind")
        if kind == "vram_scan":
            gib = rec.get("tested_bytes", 0) / (1024.0 ** 3)
            lines.append(
                f"  [vram          ] {rec.get('status'):10s} | {rec.get('seconds', 0):6.3f}s "
                f"| {gib:.2f} GiB x {rec.get('patterns', 0)} patterns | mismatches={rec.get('bit_mismatches', 0)}"
            )
        elif kind == "sm_test":
            lines.append(
                f"  [{rec.get('mode', ''):14s}] {rec.get('status'):10s} | {rec.get('seconds', 0):6.3f}s "
                f"| streams={rec.get('streams')} loops={rec.get('loops')} | sdc={rec.get('sdc_mismatches', 0)} "
                f"| cuda_err={rec.get('cuda_error', 0)}"
            )
    lines.append("-" * 72)
    lines.append(f"Kernel Xids  : {verdict['xid_count']} (codes={verdict['xid_codes']})")
    if verdict["faulting_sm_locations"]:
        lines.append(f"Faulting SMs : {', '.join(verdict['faulting_sm_locations'])}")
    if verdict["faulting_mmu_clients"]:
        lines.append(f"MMU Clients  : {', '.join(verdict['faulting_mmu_clients'])}")
    if verdict["sdc_hits"]:
        lines.append(f"SDC Hits     : {json.dumps(verdict['sdc_hits'])}")
    for ev in report.get("xid_events", [])[:10]:
        lines.append(f"  XID: {ev.get('raw', '')}")
    lines.append("=" * 72)
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    default_bin = ".\\gpu-sm-storm.exe" if platform.system() == "Windows" else "./build/gpu-sm-storm"
    parser.add_argument("--binary", default=default_bin, help="Path to gpu-sm-storm binary")
    parser.add_argument("--device", type=int, default=0, help="CUDA device index")
    parser.add_argument("--mode", default="all", help="gpu-sm-storm test mode (default: all)")
    parser.add_argument("--streams", type=int, default=8, help="Concurrent streams")
    parser.add_argument("--loops", type=int, default=40, help="Loop iterations when --duration is 0")
    parser.add_argument("--duration", type=float, default=0.0, help="Minimum duration per SM mode (seconds)")
    parser.add_argument("--vram-mb", type=int, default=0, help="VRAM scan size in MiB (0 = auto 80%% free)")
    parser.add_argument("--vram-passes", type=int, default=1, help="VRAM scan passes")
    parser.add_argument("--redact-uuid", action="store_true", help="Omit GPU UUID from saved report")
    parser.add_argument("--json-out", type=Path, help="Optional path to write full JSON report")
    parser.add_argument("--text-out", type=Path, help="Optional path to write text RMA report")
    args = parser.parse_args()

    binary = str(Path(args.binary))
    cmd = [
        binary,
        "--device", str(args.device),
        "--mode", args.mode,
        "--streams", str(args.streams),
        "--loops", str(args.loops),
        "--duration", str(args.duration),
        "--vram-mb", str(args.vram_mb),
        "--vram-passes", str(args.vram_passes),
        "--no-pause",
        "--no-log",
        "--json",
    ]

    gpu_info = query_gpu_identity(args.device)
    if args.redact_uuid and "uuid" in gpu_info:
        gpu_info["uuid"] = "<redacted>"

    samples_pwr: List[float] = []
    samples_temp: List[int] = []
    stop_evt = threading.Event()

    def poll_telemetry() -> None:
        if not shutil.which("nvidia-smi"):
            return
        while not stop_evt.is_set():
            try:
                out = subprocess.check_output(
                    [
                        "nvidia-smi",
                        "-i",
                        str(args.device),
                        "--query-gpu=power.draw,temperature.gpu",
                        "--format=csv,noheader,nounits",
                    ],
                    text=True,
                    stderr=subprocess.DEVNULL,
                    timeout=5,
                ).strip()
                parts = [p.strip() for p in out.split(",")]
                if len(parts) >= 2:
                    samples_pwr.append(float(parts[0]))
                    samples_temp.append(int(float(parts[1])))
            except (subprocess.SubprocessError, ValueError, OSError):
                pass
            stop_evt.wait(0.5)

    started_epoch = time.time()
    started_iso = datetime.datetime.now(datetime.timezone.utc).astimezone().isoformat(timespec="seconds")
    poller = threading.Thread(target=poll_telemetry, daemon=True)
    poller.start()
    try:
        proc = subprocess.run(cmd, text=True, capture_output=True)
    finally:
        stop_evt.set()
        poller.join(timeout=2)
    finished_iso = datetime.datetime.now(datetime.timezone.utc).astimezone().isoformat(timespec="seconds")

    xid_raw = read_kernel_xids_since(started_epoch - 1.0)
    xid_events = parse_xid_lines(xid_raw)
    probe_records = parse_probe_json_lines(proc.stdout)
    verdict = evaluate_verdict(proc.returncode, probe_records, xid_events)

    telemetry = {
        "samples": len(samples_pwr),
        "avg_power_w": round(sum(samples_pwr) / len(samples_pwr), 1) if samples_pwr else None,
        "max_power_w": round(max(samples_pwr), 1) if samples_pwr else None,
        "max_temp_c": max(samples_temp) if samples_temp else None,
    }

    report: Dict[str, Any] = {
        "tool": "gpu-sm-storm",
        "version": "0.1.3",
        "started_at": started_iso,
        "finished_at": finished_iso,
        "command": cmd,
        "gpu_info": gpu_info,
        "telemetry": telemetry,
        "probe_results": probe_records,
        "stderr": proc.stderr.strip(),
        "xid_events": xid_events,
        "verdict": verdict,
    }

    text_report = format_text_report(report)
    print(text_report)

    if args.json_out:
        args.json_out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    if args.text_out:
        args.text_out.write_text(text_report + "\n", encoding="utf-8")

    return 0 if verdict["verdict"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())

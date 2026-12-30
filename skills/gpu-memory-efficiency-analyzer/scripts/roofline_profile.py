#!/usr/bin/env python3
"""Run an isolated fixed-grid Roofline profile through a solver adapter.

Usage
    python roofline_profile.py --case case.json --output roofline.json -- python adapter.py

Minimal case.json (choose a safe representative grid for the target solver)
    {"label":"V3a", "kind":"algorithm", "comparison_key":"MUSCL-reacting",
     "shape":[112,64,256], "n":1835008, "dtype":"fp32"}

Optional case fields
    device_id, fingerprint (expected SHA-256), scope (data/module),
    settings (solver-specific JSON),
    kernel_match ("ordered", default, or "multiplicity" plus kernel_match_basis),
    comparison_output_equivalence {candidate_sha256, baseline_sha256, basis}
    (an external numerical verification record if baseline output bits differ),
    theoretical_traffic_bytes and theoretical_traffic_basis (the agreed logical
    interface byte model; bytes per complete operator/step, never measured DRAM),
    nominal {device_name, dtype, bandwidth_bytes_s, bandwidth_source,
             peak_flops_s, compute_source} (official specification URLs for
             that precise GPU/SKU/dtype, dense non-tensor throughput).

Adapter protocol
    Each invocation is a new process. On stdin read one UTF-8 JSON object with
    schema_version=1, operation, case, device (null for preflight), artifact_dir,
    warmup, samples, and expected_identity (null until A completes). Return
    one JSON object on stdout, log on stderr. Any operation can reply
    {status:"unavailable"|"permission_denied"|"error", reason:"..."} and exit 0.
    No tool install, driver toggle, clock lock, or privilege escalation is needed.
    The adapter writes raw profiler artifacts in the requested stage directory
    and applies its own timeouts and cleanup to any solver/profiler descendants.

    preflight -> {status:"ready", device:{id, name, architecture, idle:true},
                  tool_versions:{...}, counter_probe:{status, basis}, basis:"..."}
    Verify single accessible idle GPU and record solver/back-end, driver and
    profiler versions as available. Counter probe status is available,
    permission_denied, unavailable or unknown, from an actual attempt on the
    device (with executable/driver evidence). Report unknown if only a catalog
    was queried. Return unavailable for no usable device.
    calibration -> {status:"pass", device_id, dtype,
                    bandwidth:{low_bytes_s, high_bytes_s, reference_bytes_s, source},
                    compute:{peak_flops_s, source}}
    Measure sustained DRAM bandwidth using GPU-resident arrays larger than all
    on-chip caches with synchronized streaming microbenchmarks (record tested
    read/write mixes and allocation size) and selected-precision dense scalar
    FMA ceiling with validated executed work. Supply reference_bytes_s for the
    comparable tested mix or omit it to use the measured maximum. Report the
    measured range and both ridge endpoints. A missing
    component may use its matching nominal specification independently.

    A = timing; B = trace; C = counters; D = deep (conditional). Every successful
    reply includes status:"pass", capture_basis and identity
    {device_id, shape, n, dtype, fingerprint, input_sha256, output_sha256,
     warmup (echo actual count), synchronized:true, iterations:1}.
    Use digests of ordered actual resident input/held output bit payloads and a
    fingerprint covering build, compiled artifacts/config, launch path, and
    device/software settings. Check these outside the timed/captured region.
    The one iteration in A is a separate untimed proof of kernel inventory.
    Across A-D warm up identically, reset the same input outside the window
    if needed, and synchronize all participating streams at the end. Use a
    frozen path, disable profiler-induced replay duplications in exports,
    retain validated output, keep allocation/compilation outside the window.
    Use exact canonical kernel names with a curated one-to-one alias map only
    if the raw names differ by tool. Declare multiplicity matching only if
    independent streams can change order and dispatch membership is proven.

    A -> times_s (all requested wall-clock samples),
         timing_basis:"resident_warmed_synchronized",
         kernel_names:[...] plus kernel_evidence describing an untimed actual
         runtime dispatch inventory (launcher instrumentation/CUPTI activity).
    A has no active profiler during timing; collect the inventory separately,
    even in a separately initialized solver child using the same identity.
    If A cannot prove actual dispatches, omit kernel_names: validated wall
    timing is retained but counters and trace lack a cross-pass match.
    B -> kernels:[{name,start_ns,end_ns}, ...] (one row per logical dispatch).
    Use a common GPU clock/timeline with positive intervals; exclude CPU launch
    spans, memory copy activity and gaps. The runner unions overlaps.
    C -> kernels:[{name,dram_read_bytes,dram_write_bytes,add,mul,fma}, ...],
         counter_basis (metric names, source, units, and replay/cache policy),
         counter_dtype matching case. All counts are nonnegative integer raw
         totals per logical dispatch; floating counters are predicate-on scalar
         thread counts at the chosen precision (FADD/FMUL/FFMA or DADD/DMUL/DFMA).
         Count every logical launch once; serialize/replay policy must preserve
         the measured execution and be disclosed.
    D -> kernels:[{name, issued_instructions, warp_instructions,
                   smsp_cycles, issue_active_cycles, issue_eligible_cycles,
                   active_warp_cycles, eligible_warp_slots_cycles,
                   registers_per_thread, spill_stores_bytes, spill_loads_bytes,
                   local_read_bytes, local_write_bytes, text_bytes,
                   stall_cycles:{...}}, ...],
         stall_source (counter/tool version, aggregation and scope signature),
         stall_denominator:"issued_instructions"|"issue_active_cycles",
         stall_complete:true|false,
         instruction_cache:{bytes,basis,source}, optional static_evidence.
    Use summed raw hardware counts, matching metric scopes (cycles and warp
    instructions across SMSPs from the same launches). The runner derives
    SMSP CPI from smsp_cycles / warp_instructions, issue active and achieved
    occupancy from the supplied raw numerator/denominator pairs. Include
    the SMSP cycle scope (elapsed or active) and exact capacity denominators
    in the measurement basis. Exclude selected/not_selected from stalled bins.
    no_instruction, imc_miss, barrier, wait, short_scoreboard, long_scoreboard.
    Provide all mutually exclusive categories or a disjoint aggregate other
    for a complete comparable stack. Compiler spill bytes and SASS .text bytes
    are build evidence, and L1TEX local traffic is dynamic evidence. Allow null
    unsupported fields, including undocumented instruction cache size.

NVIDIA adapter integration
    Capture a single synchronized iteration inside cuProfilerStart/Stop after
    warmup, writing provenance outside the range. The adapter can invoke
    subprocess.run with argv lists equivalent to these CLI commands:

    nsys profile --trace=cuda --sample=none --cpuctxsw=none --cuda-graph-trace=node --capture-range=cudaProfilerApi --capture-range-end=stop --export=sqlite -o TRACE TARGET ...
    ncu --query-metrics --query-metrics-mode all
    ncu --profile-from-start off --clock-control none --cache-control none --replay-mode application --metrics METRICS --csv --page raw --print-units base TARGET ...

    METRICS is the comma-joined mapping from nvidia_counter_metrics(dtype).
    Import read_nsys_sqlite and read_ncu_raw_csv from this file to normalize B/C.
    Direct profiler and target logs to separate files; the target should write
    its own launch/identity metadata to a sidecar. Correlate actual Nsys/Ncu
    inventories to the manifest, verify single GPU, and keep raw CSV/reports.
    Read stderr/stdout for ERR_NVGPUCTRPERM. Return permission_denied and retain
    timing + theoretical throughput/traffic; never substitute estimates for
    real FLOP/DRAM measurements. Query the local deep counter catalog; raw
    stall .sum and instruction denominator must exist together. Treat sector
    counts as bytes only with an architecture-sourced conversion. NV/AMD or
    other vendor adapters may use equivalent native instrumentation and the
    same canonical units/provenance.

    NVIDIA references
    https://docs.nvidia.com/nsight-systems/UserGuide/index.html
    https://docs.nvidia.com/nsight-compute/NsightComputeCli/index.html
    https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html
"""

from __future__ import annotations

import argparse
from collections import Counter
from contextlib import closing
import csv
from decimal import Decimal, InvalidOperation
import json
import math
from pathlib import Path
import re
import sqlite3
import statistics
import subprocess
import tempfile


DEFAULT_WARMUP = 6
SHA256 = re.compile(r"^[0-9a-fA-F]{64}$")
STALL_REASONS = (
    "no_instruction", "imc_miss", "barrier", "wait", "short_scoreboard", "long_scoreboard",
)
DEEP_COUNTERS = (
    "registers_per_thread", "spill_stores_bytes", "spill_loads_bytes", "local_read_bytes",
    "local_write_bytes", "warp_instructions", "issued_instructions", "text_bytes",
    "smsp_cycles", "issue_active_cycles", "issue_eligible_cycles",
    "active_warp_cycles", "eligible_warp_slots_cycles",
)
METRIC_NAMES = (
    "wall_time_s", "active_time_s", "gpu_span_s", "throughput_cells_s",
    "logical_kernel_launches", "hbm_read_bytes", "hbm_write_bytes", "hbm_bytes",
    "add", "mul", "fma", "flops", "arithmetic_intensity", "active_flops_s",
    "active_hbm_bytes_s", "wall_flops_s", "wall_hbm_bytes_s",
    "theoretical_traffic_bytes", "equivalent_bandwidth_bytes_s",
)


class ProfileError(Exception):
    """Measurement data is missing or incompatible."""


def text(value):
    return isinstance(value, str) and bool(value.strip())


def integer(value):
    return type(value) is int and value >= 0


def number(value):
    return (
        type(value) is int and 0 < value < 10 ** 300
        or type(value) is float and math.isfinite(value) and value > 0
    )


def digest(value):
    return isinstance(value, str) and SHA256.fullmatch(value) is not None


def reject_json_constant(value):
    raise ValueError(f"Invalid non-finite JSON number {value}")


def finite_float(raw):
    value = float(raw)
    if not math.isfinite(value):
        reject_json_constant(raw)
    return value


def decode_json(raw):
    return json.loads(raw, parse_constant=reject_json_constant, parse_float=finite_float)


def save_json(path, payload):
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def nvidia_counter_metrics(dtype):
    """Return exact candidate Ncu names; require local --query-metrics support."""
    prefix = {"fp32": "f", "fp64": "d"}[dtype]
    return {
        "dram_read_bytes": "dram__bytes_read.sum",
        "dram_write_bytes": "dram__bytes_write.sum",
        **{
            op: f"smsp__sass_thread_inst_executed_op_{prefix}{op}_pred_on.sum"
            for op in ("add", "mul", "fma")
        },
    }


def read_nsys_sqlite(path, aliases=None):
    """Read one filtered CUDA capture in GPU start order; resolve short-name collisions in the adapter."""
    aliases = aliases or {}
    path = Path(path).resolve(strict=True)
    with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as conn:
        columns = {
            row[1] for row in conn.execute("PRAGMA table_info(CUPTI_ACTIVITY_KIND_KERNEL)")
        }
        if "deviceId" not in columns:
            raise ProfileError("Trace kernel table cannot establish CUDA device identity.")
        if conn.execute("SELECT COUNT(DISTINCT deviceId) FROM CUPTI_ACTIVITY_KIND_KERNEL").fetchone()[0] != 1:
            raise ProfileError("Trace must contain exactly one GPU.")
        if "globalPid" in columns and conn.execute(
            "SELECT COUNT(DISTINCT globalPid) FROM CUPTI_ACTIVITY_KIND_KERNEL"
        ).fetchone()[0] != 1:
            raise ProfileError("Trace contains more than one process.")
        # Both identifiers are strings in the same StringIds table. Prefer the
        # fully demangled name so overloaded CUDA kernel names stay distinct.
        selection = "k.shortName"
        if "demangledName" in columns:
            selection = "COALESCE(NULLIF(k.demangledName, 0), k.shortName)"
        rows = conn.execute(
            f"""SELECT StringIds.value, k.start, k.end
                FROM CUPTI_ACTIVITY_KIND_KERNEL k
                LEFT JOIN StringIds ON StringIds.id={selection}
                ORDER BY k.start, k.end, k.rowid"""
        ).fetchall()
    if not rows or any(not text(name) for name, _, _ in rows):
        raise ProfileError("Trace has no complete CUDA kernel records.")
    return [
        {"name": aliases.get(name, name), "start_ns": start, "end_ns": end}
        for name, start, end in rows
    ]


def read_ncu_raw_csv(path, dtype, aliases=None):
    """Read raw per-launch wide CSV with --print-units base and exact counter names."""
    aliases = aliases or {}
    mapping = nvidia_counter_metrics(dtype)
    required = {"ID", "Kernel Name", *mapping.values()}
    header, units, rows = None, None, []
    seen, device_ids, process_ids = set(), set(), set()
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.reader(stream):
            if required.issubset(row):
                header = row
                units = None
                continue
            if header is None or len(row) != len(header):
                continue
            record = dict(zip(header, row))
            if units is None:
                units = record
                for field, metric in mapping.items():
                    expected = "byte" if field.endswith("_bytes") else "inst"
                    if units[metric].strip().lower() != expected:
                        raise ProfileError(f"Ncu base unit for {metric} is not {expected}.")
                continue
            if not record["ID"].isdecimal():
                continue
            dispatch_id = record["ID"]
            if dispatch_id in seen:
                raise ProfileError("Ncu raw data contains duplicated logical dispatch IDs.")
            seen.add(dispatch_id)
            if record.get("Device ID"):
                device_ids.add(record["Device ID"])
            if record.get("Process ID"):
                process_ids.add(record["Process ID"])
            name = record["Kernel Name"]
            values = {"name": aliases.get(name, name)}
            try:
                for field, metric in mapping.items():
                    value = Decimal(record[metric].strip().replace(",", ""))
                    if not value.is_finite() or value < 0 or value != value.to_integral_value():
                        raise InvalidOperation
                    values[field] = int(value)
            except InvalidOperation as exc:
                raise ProfileError(f"Missing or invalid hardware counter for kernel {name}.") from exc
            rows.append(values)
    if len(device_ids) > 1 or len(process_ids) > 1:
        raise ProfileError("Ncu raw data covers more than one GPU or application process.")
    if not rows:
        raise ProfileError("Ncu raw CSV did not contain required complete metrics.")
    return rows


def validate_case(case):
    if not isinstance(case, dict) or not all(text(case.get(name)) for name in ("label", "comparison_key")):
        raise ProfileError("Case requires label and comparison_key.")
    if case.get("kind") not in ("operator", "algorithm") or case.get("dtype") not in ("fp32", "fp64"):
        raise ProfileError("Case requires kind (operator/algorithm) and dtype (fp32/fp64).")
    shape = case.get("shape")
    if not isinstance(shape, list) or not shape or not all(integer(x) and x > 0 for x in shape):
        raise ProfileError("Case shape must have positive integer dimensions.")
    if not integer(case.get("n")) or case["n"] == 0:
        raise ProfileError("Case n must be the positive integer contracted reference cell count.")
    if "fingerprint" in case and not digest(case["fingerprint"]):
        raise ProfileError("Expected build fingerprint must be SHA-256.")
    if "device_id" in case and not text(case["device_id"]):
        raise ProfileError("device_id must identify one device.")
    if "scope" in case and case["scope"] not in ("data", "module"):
        raise ProfileError("Scope is data or module.")
    if case.get("kernel_match", "ordered") not in ("ordered", "multiplicity"):
        raise ProfileError("kernel_match must be ordered or multiplicity.")
    if case.get("kernel_match") == "multiplicity" and not text(case.get("kernel_match_basis")):
        raise ProfileError("Explain why a multiplicity match is valid for independent streams.")
    theoretical = case.get("theoretical_traffic_bytes")
    if theoretical is not None and (
        not integer(theoretical) or theoretical == 0 or not text(case.get("theoretical_traffic_basis"))
    ):
        raise ProfileError("Theoretical traffic requires positive logical bytes and their basis.")
    if "nominal" in case:
        nominal = case["nominal"]
        if (
            not isinstance(nominal, dict) or not text(nominal.get("device_name"))
            or nominal.get("dtype") != case["dtype"]
        ):
            raise ProfileError("Nominal bounds must identify the exact device SKU and case dtype.")
        for key, source in (("bandwidth_bytes_s", "bandwidth_source"), ("peak_flops_s", "compute_source")):
            if key in nominal and (
                not number(nominal[key]) or not isinstance(nominal.get(source), str)
                or not nominal[source].startswith("https://")
            ):
                raise ProfileError(f"Nominal {key} requires a positive value and an official HTTPS source.")


def intervals_union(kernels):
    intervals = []
    for kernel in kernels:
        start, end = kernel.get("start_ns"), kernel.get("end_ns")
        if not (integer(start) and integer(end) and end > start):
            raise ProfileError("Invalid GPU trace kernel interval.")
        intervals.append((start, end))
    intervals.sort()
    start, stop = intervals[0]
    cursor, union = stop, stop - start
    for left, right in intervals[1:]:
        union += max(0, right - max(left, cursor))
        cursor = max(cursor, right)
    return union * 1e-9, (cursor - start) * 1e-9


def rank_region(metrics, calibration):
    ai, compute = metrics["arithmetic_intensity"], calibration.get("peak_flops_s")
    bw_low, bw_high = calibration.get("bandwidth_low_bytes_s"), calibration.get("bandwidth_high_bytes_s")
    bw_reference = calibration.get("bandwidth_bytes_s")
    if compute and metrics["active_flops_s"] is not None:
        utilization = metrics["active_flops_s"] / compute
    else:
        utilization = None
    result = {"region": "undetermined", "compute_utilization": utilization, "ridge_sensitive": None}
    if ai is None or not (compute and bw_reference and bw_low and bw_high):
        return result
    lower, upper = compute / bw_high, compute / bw_low
    ridge = compute / bw_reference
    roof = min(compute, bw_reference * ai)
    active = metrics["active_flops_s"]
    return result | {
        "region": "bandwidth" if ai < ridge else "compute",
        "ridge_sensitive": lower < upper and lower <= ai < upper,
        "ridge_flop_per_byte": ridge, "ridge_low_flop_per_byte": lower,
        "ridge_high_flop_per_byte": upper,
        "roof_utilization": active / roof if active is not None and roof else None,
    }


class Profile:
    def __init__(self, args, case, artifacts):
        self.args = args
        self.case = case
        self.root = artifacts
        self.expected = None
        self.names = None
        self.report = {
            "schema_version": 1, "result_type": "roofline", "status": "unavailable",
            "label": case["label"], "kind": case["kind"], "case": case, "device": None,
            "calibration": {}, "metrics": dict.fromkeys(METRIC_NAMES), "stages": {},
            "deep": {"status": "not_triggered"}, "diagnostics": [],
            "artifact_dir": str(artifacts),
        }
        self.metrics = self.report["metrics"]
        self.metrics["theoretical_traffic_bytes"] = case.get("theoretical_traffic_bytes")

    def call(self, operation, stage=None):
        stage = stage or operation
        artifact_dir = self.root / stage
        artifact_dir.mkdir()
        info = {"status": "error", "artifact_dir": str(artifact_dir)}
        self.report["stages"][stage] = info
        request = {
            "schema_version": 1, "operation": operation, "case": self.case,
            "device": self.report["device"], "artifact_dir": str(artifact_dir),
            "warmup": self.args.warmup, "samples": self.args.samples,
            "expected_identity": self.expected,
        }
        save_json(artifact_dir / "request.json", request)
        with (artifact_dir / "reply.raw").open("wb") as stdout, (artifact_dir / "stderr.log").open("wb") as stderr:
            try:
                process = subprocess.run(
                    self.args.adapter, input=json.dumps(request).encode("utf-8"),
                    stdout=stdout, stderr=stderr, timeout=self.args.timeout, check=False,
                )
            except (subprocess.TimeoutExpired, OSError) as exc:
                raise ProfileError(f"{operation} child failed: {exc}") from exc
        try:
            raw = (artifact_dir / "reply.raw").read_text(encoding="utf-8-sig")
            logs = (artifact_dir / "stderr.log").read_text(encoding="utf-8", errors="replace")
        except UnicodeError as exc:
            raise ProfileError(f"{operation} returned invalid UTF-8.") from exc
        if operation in {"calibration", "counters", "deep"} and "ERR_NVGPUCTRPERM" in raw + logs:
            info["status"] = "permission_denied"
            raise ProfileError("ERR_NVGPUCTRPERM (GPU counter access unavailable).")
        if process.returncode:
            raise ProfileError(f"{operation} child exited with code {process.returncode}.")
        try:
            reply = decode_json(raw)
        except ValueError as exc:
            raise ProfileError(f"{operation} did not return one valid JSON object.") from exc
        if not isinstance(reply, dict):
            raise ProfileError(f"{operation} did not return a JSON object.")
        expected_status = "ready" if operation == "preflight" else "pass"
        if reply.get("status") != expected_status:
            if reply.get("status") in ("permission_denied", "unavailable"):
                info["status"] = reply["status"]
            raise ProfileError(str(reply.get("reason", f"{operation} did not confirm {expected_status}.")))
        return reply

    def record_issue(self, stage, error):
        detail = str(error)
        info = self.report["stages"].setdefault(stage, {"status": "error"})
        info["detail"] = detail
        self.report["diagnostics"].append(f"{stage}: {detail}")

    def check_identity(self, reply):
        identity = reply.get("identity")
        if not isinstance(identity, dict) or not text(reply.get("capture_basis")):
            raise ProfileError("Capture identity and capture basis are required.")
        required = {
            "device_id": self.report["device"]["id"], "shape": self.case["shape"],
            "n": self.case["n"], "dtype": self.case["dtype"], "warmup": self.args.warmup,
            "synchronized": True, "iterations": 1,
        }
        if any(
            type(identity.get(key)) is not type(value) or identity[key] != value
            for key, value in required.items()
        ):
            raise ProfileError("Capture device, shape, dtype, warmup or iteration scope differs.")
        normalized = dict(required)
        for key in ("fingerprint", "input_sha256", "output_sha256"):
            if not digest(identity.get(key)):
                raise ProfileError(f"Capture lacks SHA-256 evidence for {key}.")
            normalized[key] = identity[key].lower()
        configured = self.case.get("fingerprint")
        if configured and configured.lower() != normalized["fingerprint"]:
            raise ProfileError("Capture fingerprint does not match the frozen case.")
        if self.expected is not None and self.expected != normalized:
            raise ProfileError("Capture changed build path, input or output compared with unprofiled A.")
        return normalized

    def check_names(self, reply):
        kernels = reply.get("kernels")
        if not isinstance(kernels, list) or not kernels or not all(
            isinstance(kernel, dict) and text(kernel.get("name")) for kernel in kernels
        ):
            raise ProfileError("Capture has no complete per-launch kernel inventory.")
        names = [kernel["name"] for kernel in kernels]
        if self.names is None:
            raise ProfileError("Unprofiled A did not verify actual launch inventory.")
        if self.case.get("kernel_match") == "multiplicity":
            matches = Counter(names) == Counter(self.names)
        else:
            matches = names == self.names
        if not matches:
            raise ProfileError("Capture kernel count, names or requested dispatch order differ from A.")
        return kernels

    def preflight(self):
        reply = self.call("preflight")
        device = reply.get("device")
        if not isinstance(device, dict) or not all(text(device.get(key)) for key in ("id", "name")):
            raise ProfileError("Preflight needs an explicit physical GPU identity.")
        if self.case.get("device_id", device["id"]) != device["id"]:
            raise ProfileError("Preflight selected a different GPU than the case.")
        if device.get("idle") is not True or not text(reply.get("basis")):
            raise ProfileError("Preflight did not confirm a dedicated idle device.")
        self.report["device"] = device
        self.report["tool_versions"] = reply.get("tool_versions")
        probe = reply.get("counter_probe")
        if probe is None:
            probe = {"status": "unknown", "basis": "An actual counter permission probe was not reported."}
        if (
            not isinstance(probe, dict)
            or probe.get("status") not in ("unknown", "available", "unavailable", "permission_denied")
            or not text(probe.get("basis"))
        ):
            raise ProfileError("Invalid preflight hardware-counter access evidence.")
        self.report["counter_probe"] = probe
        self.report["stages"]["preflight"].update(status="ready", basis=reply["basis"])

    def calibrate(self):
        calibrated = self.report["calibration"]
        try:
            reply = self.call("calibration")
            if reply.get("device_id") != self.report["device"]["id"] or reply.get("dtype") != self.case["dtype"]:
                raise ProfileError("Calibration was obtained on a different GPU or dtype.")
            bandwidth, compute = reply.get("bandwidth"), reply.get("compute")
            if isinstance(bandwidth, dict) and text(bandwidth.get("source")):
                low, high = bandwidth.get("low_bytes_s"), bandwidth.get("high_bytes_s")
                reference = bandwidth.get("reference_bytes_s", high)
                if number(low) and number(high) and number(reference) and low <= reference <= high:
                    calibrated.update(
                        bandwidth_bytes_s=reference, bandwidth_low_bytes_s=low,
                        bandwidth_high_bytes_s=high, bandwidth_kind="measured",
                        bandwidth_source=bandwidth["source"],
                    )
            if isinstance(compute, dict) and number(compute.get("peak_flops_s")) and text(compute.get("source")):
                calibrated.update(
                    peak_flops_s=compute["peak_flops_s"], compute_kind="measured",
                    compute_source=compute["source"],
                )
            status = "pass" if "bandwidth_bytes_s" in calibrated and "peak_flops_s" in calibrated else "partial"
            self.report["stages"]["calibration"]["status"] = status
            if status == "partial":
                self.record_issue("calibration", "One or both measured ceilings unavailable.")
        except ProfileError as exc:
            self.record_issue("calibration", exc)
        nominal = self.case.get("nominal", {})
        if nominal.get("device_name") != self.report["device"]["name"]:
            if nominal:
                self.record_issue("calibration_nominal", "Official specification SKU differs from selected GPU.")
            return
        if "bandwidth_bytes_s" not in calibrated and "bandwidth_bytes_s" in nominal:
            bw = nominal["bandwidth_bytes_s"]
            calibrated.update(
                bandwidth_bytes_s=bw, bandwidth_low_bytes_s=bw, bandwidth_high_bytes_s=bw,
                bandwidth_source=nominal["bandwidth_source"], bandwidth_kind="nominal",
            )
        if "peak_flops_s" not in calibrated and "peak_flops_s" in nominal:
            calibrated.update(
                peak_flops_s=nominal["peak_flops_s"], compute_source=nominal["compute_source"],
                compute_kind="nominal",
            )

    def timing(self):
        medians = []
        for index in range(1, self.args.rounds + 1):
            stage = f"timing_{index}"
            try:
                reply = self.call("timing", stage)
                identity = self.check_identity(reply)
                times = reply.get("times_s")
                if (
                    reply.get("timing_basis") != "resident_warmed_synchronized"
                    or not isinstance(times, list) or len(times) != self.args.samples
                    or not all(number(value) for value in times)
                ):
                    raise ProfileError("Timing lacks requested synchronized resident samples.")
                names = reply.get("kernel_names")
                if isinstance(names, list) and names and all(text(name) for name in names) and text(reply.get("kernel_evidence")):
                    if self.names is None:
                        self.names = names
                    else:
                        self.check_names({"kernels": [{"name": name} for name in names]})
                else:
                    self.record_issue(stage, "Untimed actual launch manifest unavailable.")
                if self.expected is None:
                    self.expected = identity
                    self.case["fingerprint"] = identity["fingerprint"]
                medians.append(statistics.median(times))
                self.report["stages"][stage].update(status="pass", basis=reply["capture_basis"])
            except ProfileError as exc:
                self.record_issue(stage, exc)
                break
        if len(medians) != self.args.rounds:
            self.report["stages"]["timing"] = {"status": "error", "verified_rounds": len(medians)}
            return False
        wall = statistics.median(medians)
        self.metrics.update(wall_time_s=wall, throughput_cells_s=self.case["n"] / wall)
        theoretical = self.metrics["theoretical_traffic_bytes"]
        if theoretical:
            self.metrics["equivalent_bandwidth_bytes_s"] = theoretical / wall
        self.report["timing_round_medians_s"] = medians
        self.report["capture_identity"] = self.expected | {"kernel_names": self.names}
        if self.names:
            self.metrics["logical_kernel_launches"] = len(self.names)
        self.report["stages"]["timing"] = {
            "status": "pass", "verified_rounds": len(medians),
            "dispatch_inventory_verified": self.names is not None,
        }
        return True

    def trace(self):
        reply = self.call("trace")
        self.check_identity(reply)
        kernels = self.check_names(reply)
        active, span = intervals_union(kernels)
        self.metrics.update(active_time_s=active, gpu_span_s=span)
        self.report["stages"]["trace"].update(status="pass", basis=reply["capture_basis"])

    def counters(self):
        reply = self.call("counters")
        self.check_identity(reply)
        kernels = self.check_names(reply)
        if reply.get("counter_dtype") != self.case["dtype"] or not text(reply.get("counter_basis")):
            raise ProfileError("Hardware counter precision or counter definitions unavailable.")
        totals = {}
        for field in ("dram_read_bytes", "dram_write_bytes", "add", "mul", "fma"):
            values = [kernel.get(field) for kernel in kernels]
            if not all(integer(value) for value in values):
                raise ProfileError(f"Counter {field} is unavailable for one or more matched launches.")
            totals[field] = sum(values)
        hbm = totals["dram_read_bytes"] + totals["dram_write_bytes"]
        flops = totals["add"] + totals["mul"] + 2 * totals["fma"]
        wall, active = self.metrics["wall_time_s"], self.metrics["active_time_s"]
        self.metrics.update(
            hbm_read_bytes=totals["dram_read_bytes"], hbm_write_bytes=totals["dram_write_bytes"],
            add=totals["add"], mul=totals["mul"], fma=totals["fma"], flops=flops,
            hbm_bytes=hbm, arithmetic_intensity=flops / hbm if hbm else None,
            wall_flops_s=flops / wall, wall_hbm_bytes_s=hbm / wall,
            active_flops_s=flops / active if active else None,
            active_hbm_bytes_s=hbm / active if active else None,
        )
        if hbm == 0 or flops == 0:
            self.record_issue("counters", "Measured zero FLOP or DRAM consumption lacks a positive log coordinate.")
        self.report["counter_basis"] = reply["counter_basis"]
        self.report["stages"]["counters"].update(status="pass", basis=reply["counter_basis"])

    def diagnose(self):
        diagnosis = rank_region(self.metrics, self.report["calibration"])
        diagnosis["compute_utilization_threshold"] = self.args.compute_threshold
        triggers = []
        utilization = diagnosis["compute_utilization"]
        if utilization is not None and utilization < self.args.compute_threshold:
            if diagnosis["region"] == "compute":
                triggers.append("compute_region_low_peak_utilization")
            elif diagnosis["ridge_sensitive"]:
                triggers.append("compute_region_possible_within_ridge_range")
        if self.args.baseline:
            baseline = decode_json(self.args.baseline.read_text(encoding="utf-8-sig"))
            change = compare(self.report, baseline, self.args.comparison_threshold)
            diagnosis["comparison"] = change
            if change.get("hbm_dropped_and_wall_increased"):
                triggers.append("hbm_traffic_dropped_but_wall_time_increased")
        diagnosis["deep_triggers"] = triggers
        self.report["diagnosis"] = diagnosis
        return bool(triggers)

    def deep(self):
        reply = self.call("deep")
        self.check_identity(reply)
        kernels = self.check_names(reply)
        result = summarize_deep(reply, kernels, self.report["device"])
        result["artifact_dir"] = self.report["stages"]["deep"]["artifact_dir"]
        self.report["deep"] = result
        self.report["stages"]["deep"].update(status=result["status"], basis=reply["capture_basis"])

    def run(self):
        try:
            self.preflight()
        except ProfileError as exc:
            self.record_issue("preflight", exc)
            return
        self.calibrate()
        if not self.timing():
            return
        gate = self.report["counter_probe"]
        if gate["status"] in ("permission_denied", "unavailable"):
            for stage in ("trace", "counters"):
                self.report["stages"][stage] = {"status": "skipped", "detail": gate["basis"]}
            self.report["diagnostics"].append(f"Hardware-counter preflight: {gate['basis']}")
        else:
            for stage in ("trace", "counters"):
                try:
                    getattr(self, stage)()
                except ProfileError as exc:
                    self.record_issue(stage, exc)
            if self.report["stages"]["counters"]["status"] == "permission_denied":
                self.metrics.update(active_time_s=None, gpu_span_s=None)
        self.report["status"] = "partial"
        required = ("active_flops_s", "wall_flops_s", "arithmetic_intensity", "active_hbm_bytes_s")
        if all(number(self.metrics[name]) for name in required) and all(
            key in self.report["calibration"] for key in ("bandwidth_bytes_s", "peak_flops_s")
        ):
            self.report["status"] = "complete"
        try:
            triggered = self.diagnose()
        except (OSError, ValueError, ProfileError) as exc:
            self.record_issue("diagnosis", exc)
            triggered = False
        if self.args.deep == "off":
            self.report["deep"]["status"] = "disabled"
        elif self.args.deep == "force" or triggered:
            if gate["status"] in ("permission_denied", "unavailable") or (
                self.report["stages"]["counters"]["status"] == "permission_denied"
            ):
                self.report["deep"] = {"status": "unavailable", "detail": "Hardware-counter access unavailable."}
                return
            try:
                self.deep()
            except ProfileError as exc:
                self.report["deep"].update(status="unavailable", detail=str(exc))
                self.record_issue("deep", exc)


def compare(candidate, baseline, threshold):
    if not isinstance(baseline, dict) or baseline.get("result_type") != "roofline":
        raise ProfileError("Baseline must be a single Roofline report.")
    fields = ("shape", "n", "dtype", "scope", "comparison_key")
    current_case, prior_case = candidate["case"], baseline.get("case") or {}
    current_device, prior_device = candidate.get("device") or {}, baseline.get("device") or {}
    if (
        not isinstance(prior_case, dict) or not isinstance(prior_device, dict)
        or candidate["kind"] != baseline.get("kind")
        or any(current_case.get(key) != prior_case.get(key) for key in fields)
        or current_device.get("id") != prior_device.get("id")
        or current_device.get("name") != prior_device.get("name")
    ):
        raise ProfileError("Baseline does not share the case grid, dtype, comparison key and physical GPU.")
    current_identity = candidate.get("capture_identity", {})
    prior_identity = baseline.get("capture_identity", {})
    if not isinstance(prior_identity, dict) or any(
        current_identity.get(key) != prior_identity.get(key) for key in ("input_sha256", "warmup")
    ):
        raise ProfileError("Baseline differs in numerical input or warmup.")
    current_output, prior_output = current_identity.get("output_sha256"), prior_identity.get("output_sha256")
    if not digest(current_output) or not digest(prior_output):
        raise ProfileError("Baseline comparison needs both fixed-grid output digests.")
    output_basis = "bitwise_output_sha256"
    if current_output != prior_output:
        proof = current_case.get("comparison_output_equivalence")
        if (
            not isinstance(proof, dict) or not text(proof.get("basis"))
            or proof.get("candidate_sha256") != current_output
            or proof.get("baseline_sha256") != prior_output
        ):
            raise ProfileError("Baseline outputs differ; provide a validated numerical equivalence record.")
        output_basis = proof["basis"]
    if candidate.get("counter_basis") != baseline.get("counter_basis"):
        raise ProfileError("Baseline differs in hardware counter definition or replay/cache policy.")
    current, prior = candidate["metrics"], baseline.get("metrics") or {}
    if not isinstance(prior, dict) or not all(
        number(row.get(key)) for row in (current, prior) for key in ("hbm_bytes", "wall_time_s")
    ):
        return {"status": "unavailable", "label": baseline.get("label"), "relative_threshold": threshold}
    hbm_change = current["hbm_bytes"] / prior["hbm_bytes"] - 1
    wall_change = current["wall_time_s"] / prior["wall_time_s"] - 1
    return {
        "status": "comparable", "label": baseline.get("label"), "relative_threshold": threshold,
        "hbm_relative_change": hbm_change, "wall_relative_change": wall_change,
        "hbm_dropped_and_wall_increased": hbm_change < -threshold and wall_change > threshold,
        "output_equivalence_basis": output_basis, "counter_basis": candidate.get("counter_basis"),
    }


def summarize_deep(reply, kernels, device):
    evidence = reply.get("instruction_cache")
    if evidence is not None and (
        not isinstance(evidence, dict) or not number(evidence.get("bytes"))
        or not all(text(evidence.get(key)) for key in ("basis", "source"))
    ):
        raise ProfileError("Instruction cache size needs explicit architecture scope and provenance.")
    totals = {}
    for field in DEEP_COUNTERS:
        values = [kernel.get(field) for kernel in kernels]
        if any(value is not None and not integer(value) for value in values):
            raise ProfileError(f"Invalid raw deep metric {field}.")
        if field in {"registers_per_thread", "spill_stores_bytes", "spill_loads_bytes", "text_bytes"}:
            continue
        totals[field] = sum(values) if all(integer(value) for value in values) else None
    derived = {}
    for name, numerator, denominator in (
        ("smsp_cpi", "smsp_cycles", "warp_instructions"),
        ("issue_active_fraction", "issue_active_cycles", "issue_eligible_cycles"),
        ("achieved_occupancy", "active_warp_cycles", "eligible_warp_slots_cycles"),
    ):
        observed, eligible = totals[numerator], totals[denominator]
        value = observed / eligible if observed is not None and eligible else None
        if name != "smsp_cpi" and value is not None and value > 1:
            raise ProfileError(f"{name} numerator exceeds compatible denominator.")
        derived[name] = value
    stalls = {}
    seen = set()
    for kernel in kernels:
        counts = kernel.get("stall_cycles") or {}
        if not isinstance(counts, dict) or any(not integer(value) for value in counts.values()):
            raise ProfileError("Warp stall cycles must be actual nonnegative integer raw counts.")
        seen.update(counts)
    source = reply.get("stall_source")
    denominator = reply.get("stall_denominator")
    denominator_units = {
        "issued_instructions": ("cycles_per_issued_instruction", "issued warp instructions"),
        "issue_active_cycles": ("cycles_per_issue_active_cycle", "issue-active SMSP cycles"),
    }
    amount, unit, complete_counts = None, None, False
    if isinstance(denominator, str) and denominator in denominator_units:
        amount = totals[denominator]
    basis = None
    if amount and text(source):
        complete_counts = all(seen.issubset(kernel.get("stall_cycles") or {}) for kernel in kernels)
        for reason in STALL_REASONS:
            values = [(kernel.get("stall_cycles") or {}).get(reason) for kernel in kernels]
            if all(integer(value) for value in values):
                stalls[reason] = sum(values) / amount
        complete_counts = (
            complete_counts and reply.get("stall_complete") is True
            and all(reason in stalls for reason in STALL_REASONS)
        )
        if complete_counts:
            extras = seen.difference((*STALL_REASONS, "selected", "not_selected"))
            stalls["other"] = sum(
                (kernel.get("stall_cycles") or {})[reason] for kernel in kernels for reason in extras
            ) / amount
        if stalls:
            unit, denominator_label = denominator_units[denominator]
            basis = f"{device['id']} | {source} | sum warp-stall cycles / sum {denominator_label}"
    complete = (
        complete_counts and evidence and all(value is not None for value in derived.values())
        and all(all(integer(kernel.get(key)) for key in DEEP_COUNTERS) for kernel in kernels)
    )
    if evidence and evidence.get("level") == "L1_instruction":
        kernels = [
            kernel | {"text_to_l1i_capacity_ratio": kernel["text_bytes"] / evidence["bytes"]}
            if integer(kernel.get("text_bytes")) else kernel
            for kernel in kernels
        ]
    return {
        "status": "complete" if complete else "partial", "kernels": kernels, **totals, **derived,
        "stall_basis": basis, "stall_source": source,
        "stall_complete": complete_counts, "stall_cycles_per_instruction": stalls,
        "stall_unit": unit,
        "instruction_cache": evidence, "static_evidence": reply.get("static_evidence"),
    }


def export_csv(path, report):
    calibration, metrics = report["calibration"], report["metrics"]
    diagnosis, deep = report.get("diagnosis", {}), report["deep"]
    comparison = diagnosis.get("comparison", {})
    row = {
        "label": report["label"], "kind": report["kind"], "status": report["status"],
        "gpu_name": (report["device"] or {}).get("name"),
        "shape": "x".join(map(str, report["case"]["shape"])),
        "n": report["case"]["n"], "dtype": report["case"]["dtype"],
        **calibration, **metrics, "ridge_region": diagnosis.get("region"),
        "ridge_flop_per_byte": diagnosis.get("ridge_flop_per_byte"),
        "ridge_low_flop_per_byte": diagnosis.get("ridge_low_flop_per_byte"),
        "ridge_high_flop_per_byte": diagnosis.get("ridge_high_flop_per_byte"),
        "ridge_sensitive": diagnosis.get("ridge_sensitive"),
        "compute_utilization": diagnosis.get("compute_utilization"), "deep_status": deep["status"],
        "counter_basis": report.get("counter_basis"), "stall_basis": deep.get("stall_basis"),
        "stall_unit": deep.get("stall_unit"),
        "theoretical_traffic_basis": report["case"].get("theoretical_traffic_basis"),
        "baseline_label": comparison.get("label"),
        "hbm_relative_change": comparison.get("hbm_relative_change"),
        "wall_relative_change": comparison.get("wall_relative_change"),
        "output_equivalence_basis": comparison.get("output_equivalence_basis"),
        "deep_triggers": " | ".join(diagnosis.get("deep_triggers", [])),
        **{f"stall_{key}": value for key, value in deep.get("stall_cycles_per_instruction", {}).items()},
        "artifact_dir": report["artifact_dir"], "diagnostics": " | ".join(report["diagnostics"]),
    }
    # Preserve arbitrary user labels and tool-derived strings safely in spreadsheet viewers.
    row = {
        key: "'" + value if isinstance(value, str) and value.startswith(("=", "+", "-", "@", "\t", "\r")) else value
        for key, value in row.items()
    }
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(row))
        writer.writeheader()
        writer.writerow(row)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__.splitlines()[0], epilog="See the source docstring for adapter protocol.",
    )
    parser.add_argument("--case", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path, help="JSON result; a sibling .csv is also written.")
    parser.add_argument("--artifact-dir", type=Path, help="Parent directory for this run's isolated evidence.")
    parser.add_argument("--baseline", type=Path, help="Prior compatible Roofline JSON for automatic slowdown detection.")
    parser.add_argument("--timeout", type=float, default=600, help="Per-child timeout in seconds.")
    parser.add_argument("--warmup", type=int, default=DEFAULT_WARMUP)
    parser.add_argument("--samples", type=int, default=5)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--deep", choices=("auto", "off", "force"), default="auto")
    parser.add_argument("--compute-threshold", type=float, default=.5)
    parser.add_argument("--comparison-threshold", type=float, default=0.0,
                        help="Optional noise threshold for relative HBM/time changes (default 0).")
    parser.add_argument("adapter", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if args.adapter[:1] == ["--"]:
        args.adapter.pop(0)
    if (
        not args.adapter or not number(args.timeout) or args.warmup < 1 or args.samples < 2
        or args.rounds < 2 or not 0 < args.compute_threshold <= 1
        or not 0 <= args.comparison_threshold < 1 or args.output.suffix.lower() != ".json"
    ):
        parser.error("Require an adapter and a .json output, positive timeout, warmup, two samples/rounds, and valid thresholds.")
    try:
        case = decode_json(args.case.read_text(encoding="utf-8-sig"))
        validate_case(case)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        parent = args.artifact_dir or args.output.parent
        parent.mkdir(parents=True, exist_ok=True)
        artifacts = Path(tempfile.mkdtemp(prefix="roofline-evidence-", dir=parent)).resolve()
        profile = Profile(args, case, artifacts)
        profile.run()
        save_json(args.output, profile.report)
        export_csv(args.output.with_suffix(".csv"), profile.report)
    except (OSError, UnicodeError, ValueError, ProfileError) as exc:
        parser.error(str(exc))
    print(f"{profile.report['status']}: {args.output}")
    return 2 if profile.report["status"] == "unavailable" else 0


if __name__ == "__main__":
    raise SystemExit(main())

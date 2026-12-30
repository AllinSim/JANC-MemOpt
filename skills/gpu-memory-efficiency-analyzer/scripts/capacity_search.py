#!/usr/bin/env python3
"""Search a single GPU's capacity for one contract, or collect one static estimate.

Example
    python capacity_search.py --label GS5 --kind operator --scope data --k-slots 28 --precision fp32 --precision-source "verified GS5 contract and compiled dtype" --output gs5.json -- python gs5_adapter.py

Numerical precision is case metadata established during solver inspection.
Report the selected precision and its evidence with --precision and
--precision-source. Describe mixed-precision fields or accumulators with
--precision-details. The default unknown preserves legacy behavior.
Equivalent FP32 slots remain a memory accounting unit for every precision.

The adapter is an executable launched without a shell, once per request. It reads
one UTF-8 JSON object on stdin, writes one JSON object on stdout, logs on stderr,
and exits 0 for protocol replies, including recognized GPU OOM. Prefer an
in-process backend or a direct native executable. An adapter supervising a
solver child must set its own shorter timeout, isolate solver handles from the
protocol pipes, and terminate and reap the solver and its children on failure.
The outer timeout can terminate the adapter only. Set backend environment variables
before framework import. Preserve the contracted implementation and retain all
ports on the same GPU until the synchronized probe ends.

Every request has schema_version=1, operation, label, kind, and scope.

* For calibrate, reply {"status":"ready","device_id": "...","gpu_name":"...",
  "idle":true,"m_avail_bytes":123,"calibration_basis":"..."} with optional
  m_total_bytes and environment. Calibrate the driver-available device budget
  before solver allocation/preallocation, excluding external device activity.
  Report {"status":"no_gpu","reason":"..."} for confirmed absence. Report a
  busy GPU or an initialization failure as an error.
* The probe request includes device_id, grid, purpose ("capacity", "active_peak",
  or "timing"), verify_contract, and timing_samples. The grid contains n,
  k_slots, and optionally shape/id/adapter_args. Reply with device_id and
  either {"status":"pass","synchronized":true} or
  {"status":"oom","oom_reason":"native device allocation error"}.
  Classify a genuine allocation failure on the target GPU only as OOM.
  Compilation, invalid geometry, CPU OOM, crashes, and other failures are errors.
* A pass with verify_contract=true includes contract.input_ports and
  contract.output_ports arrays of {"name":"...", "ranges":[[address,nbytes],...]},
  plus before_sha256 and after_sha256 on every input. List all logical ports
  from the approved contract. Use raw bit digests of the same live device
  storage before execution and after synchronization, including any signed zero
  bits. Ranges must describe device byte intervals for the actual memory each
  port accesses. Retain original input addresses through output materialization.
  Include contract.outputs_finite=true and contract.physical_checks with named,
  true results for the applicable admissibility checks. Capture validation
  without extra device buffers contaminating the tested execution window.
  Evidence from snapshots complements inspection of intermediate mutation,
  donation settings, offload, backend pointer semantics and stage lifetimes.
* A pass may include peak {"bytes":..., "kind":"active"|"device_delta"|
  "sampled_device_delta"|"device_process"|"allocator_reserved", "basis":"...",
  "preallocation":false, "baseline_subtracted":true, "covers_case":true}.
  For purpose=active_peak disable preallocation in the new child and subtract
  only the idle/static runtime baseline, retaining contracted support storage.
  Account for native allocations across the execution window. Report active
  buffers separately from reserved pools or sampled process residency.
* A pass may include components {"io_ports_bytes":..., "support_bytes":...,
  "temp_workspace_bytes":..., "kind":"compiled_plan"|"active_peak",
  "basis":"...", "complete":true}. Give disjoint components at one common
  reference grid. For active_peak, use the same process, measurement basis and
  high-water snapshot as peak, with I/O from that accounting convention.
  Complete means the declared resident numerical I/O,
  support and dynamic workspace are all included, including native
  allocations outside the compiler plan. Unknown components may be null.
* A timing pass includes timing_seconds (one positive host wall-clock sample
  per requested execution) and timing_evidence="resident_warmed_synchronized".
  Time the ordinary execution path from dispatch to synchronization after warmup,
  excluding compilation, input generation/transfer, profiling and validation.
  Use the capacity allocation policy and release previous outputs as applicable.
* The static request includes grid. Reply {"status":"estimate","basis":"...",
  "m_peak_estimate_bytes":...} with optional components of kind static_estimate,
  or {"status":"unavailable","reason":"..."} if only the mathematical bound
  can be obtained. Never classify an estimate as GPU OOM or measured usage.

Any operation can report {"status":"error","reason":"..."}. For a custom grid
family use --grid-file with a JSON array of objects with increasing n and optional
shape, id, adapter_args and k_slots (a per-grid override of --k-slots). Use a
single family and case with monotone pass/OOM behavior. Reports use fractions
for efficiencies, bytes for memory and equivalent FP32 slots per reference cell.
"""

import argparse
import json
import math
import statistics
import string
import subprocess
from pathlib import Path


SLOT_BYTES = 4
COMPONENTS = ("io_ports", "support", "temp_workspace")
PEAK_KINDS = {
    "active", "device_delta", "sampled_device_delta", "device_process",
    "allocator_reserved",
}


class BenchmarkError(Exception):
    """A test result cannot support the requested inference."""


def positive_int(value):
    return type(value) is int and value > 0


def positive_number(value):
    return type(value) in (int, float) and math.isfinite(value) and value > 0


def has_text(value):
    return isinstance(value, str) and bool(value.strip())


def reject_constant(value):
    raise ValueError(f"Non-finite JSON number {value}")


def finite_float(value):
    number = float(value)
    if not math.isfinite(number):
        reject_constant(value)
    return number


def decode_json(payload):
    return json.loads(payload, parse_float=finite_float, parse_constant=reject_constant)


def load_grids(args):
    if args.grid_file:
        grids = decode_json(args.grid_file.read_text(encoding="utf-8-sig"))
    else:
        grids = [
            {"n": (8 * k) ** 3, "shape": [8 * k] * 3}
            for k in range(1, args.max_k + 1)
        ]
    if not isinstance(grids, list) or not grids:
        raise ValueError("Grid family must be a nonempty JSON array.")
    previous_n = 0
    for grid in grids:
        if not isinstance(grid, dict) or not positive_int(grid.get("n")):
            raise ValueError("Each grid must declare a positive integer n.")
        if grid["n"] <= previous_n:
            raise ValueError("Grid n values must be strictly increasing.")
        previous_n = grid["n"]
        grid.setdefault("k_slots", args.k_slots)
        if not positive_number(grid["k_slots"]):
            raise ValueError("Each grid requires positive k_slots or --k-slots.")
        if "shape" in grid and (
            not isinstance(grid["shape"], list) or not grid["shape"]
            or not all(positive_int(dimension) for dimension in grid["shape"])
        ):
            raise ValueError("Grid shape must contain positive integer dimensions.")
    return grids


def sha256_digest(value):
    return isinstance(value, str) and len(value) == 64 and all(
        character in string.hexdigits for character in value
    )


def port_ranges(ports, role):
    if not isinstance(ports, list) or not ports:
        raise BenchmarkError(f"Contract evidence requires {role}_ports.")
    names, intervals = set(), []
    for port in ports:
        if not isinstance(port, dict) or not has_text(port.get("name")):
            raise BenchmarkError(f"Every {role} port needs a name.")
        name = port["name"]
        if name in names:
            raise BenchmarkError(f"Duplicate {role} port name {name}.")
        names.add(name)
        if role == "input":
            before = port.get("before_sha256")
            after = port.get("after_sha256")
            if not (sha256_digest(before) and sha256_digest(after)):
                raise BenchmarkError(f"Missing bitwise input evidence for {name}.")
            if before.lower() != after.lower():
                raise BenchmarkError(f"Input port {name} changed bitwise.")
        ranges = port.get("ranges")
        if not isinstance(ranges, list) or not ranges:
            raise BenchmarkError(f"Missing device byte ranges for port {name}.")
        for interval in ranges:
            if not isinstance(interval, list) or len(interval) != 2 or not all(
                positive_int(value) for value in interval
            ):
                raise BenchmarkError(f"Invalid device byte range for port {name}.")
            address, nbytes = interval
            intervals.append((address, address + nbytes, name))
    return intervals


def check_contract(evidence):
    if not isinstance(evidence, dict) or evidence.get("outputs_finite") is not True:
        raise BenchmarkError("Output finiteness was not confirmed.")
    checks = evidence.get("physical_checks")
    if not isinstance(checks, dict) or not checks or not all(
        has_text(name) and result is True for name, result in checks.items()
    ):
        raise BenchmarkError("A physics admissibility check failed or lacks evidence.")
    inputs = port_ranges(evidence.get("input_ports"), "input")
    outputs = port_ranges(evidence.get("output_ports"), "output")
    for i, (start, end, name) in enumerate(outputs):
        for other_start, other_end, other_name in inputs:
            if start < other_end and other_start < end:
                raise BenchmarkError(f"Output {name} aliases input {other_name}.")
        for other_start, other_end, other_name in outputs[:i]:
            if name != other_name and start < other_end and other_start < end:
                raise BenchmarkError(f"Outputs {name} and {other_name} alias.")
    return sorted(checks)


def read_peak(reply):
    peak = reply.get("peak")
    if peak is None:
        return None
    if (
        not isinstance(peak, dict) or not positive_int(peak.get("bytes"))
        or not isinstance(peak.get("kind"), str) or peak["kind"] not in PEAK_KINDS
        or not has_text(peak.get("basis"))
    ):
        raise BenchmarkError("Invalid peak measurement or missing measurement basis.")
    return peak


def is_active_peak(peak):
    return (
        peak and peak["kind"] in {"active", "device_delta", "sampled_device_delta"}
        and peak.get("preallocation") is False
        and peak.get("baseline_subtracted") is True
        and peak.get("covers_case") is True
    )


def attach_components(report, components, n, *, static=False, same_run_peak=None):
    valid_kinds = {"static_estimate"} if static else {"compiled_plan", "active_peak"}
    if components is not None and (
        not isinstance(components, dict) or not isinstance(components.get("kind"), str)
        or components["kind"] not in valid_kinds
        or not has_text(components.get("basis"))
    ):
        raise BenchmarkError("Invalid component accounting basis.")
    denominator = n * SLOT_BYTES
    measured_bytes = {}
    if components is not None:
        for name in COMPONENTS:
            size = components.get(f"{name}_bytes")
            if size is None:
                continue
            if type(size) is not int or size < 0:
                raise BenchmarkError(f"Invalid byte count for {name}.")
            measured_bytes[name] = size
        for name, size in measured_bytes.items():
            report["slots_per_cell"][name] = size / denominator
        report["component_basis"] = components["basis"]
        report["component_kind"] = components["kind"]
        report["component_complete"] = (
            components.get("complete") is True and len(measured_bytes) == len(COMPONENTS)
        )
    if static:
        return
    if same_run_peak is not None:
        if report.get("component_complete"):
            report["components_peak_bytes"] = same_run_peak
            residual = same_run_peak - sum(measured_bytes.values())
            report["decomposition_residual_slots"] = residual / denominator
            if residual:
                report["diagnostics"].append(
                    f"Measured active peak minus classified components is {residual:+d} bytes."
                )
            if residual < 0:
                return
        footprint = same_run_peak
        margin_basis = "measured_active_peak"
    elif report.get("component_kind") == "compiled_plan" and report["component_complete"]:
        footprint = sum(measured_bytes.values())
        margin_basis = "compiled_plan_estimate"
    else:
        return
    remainder = report["m_avail_bytes"] - footprint
    if remainder >= 0:
        report["slots_per_cell"]["card_margin"] = remainder / denominator
        report["card_margin_basis"] = margin_basis
    else:
        report["diagnostics"].append(
            f"The accounting footprint exceeds the calibrated budget by {-remainder} bytes."
        )


class Experiment:
    def __init__(self, args, grids):
        self.args = args
        self.grids = grids
        self.device_id = None
        self.outcomes = {}
        self.report = {
            "schema_version": 1,
            "label": args.label,
            "kind": args.kind,
            "scope": args.scope,
            "precision": args.precision,
            "precision_details": args.precision_details,
            "precision_source": args.precision_source,
            "measurement_mode": "static" if args.static else "gpu",
            "status": "inconclusive",
            "slot_bytes": SLOT_BYTES,
            "k_is_constant": all(grid["k_slots"] == grids[0]["k_slots"] for grid in grids),
            "slots_per_cell": dict.fromkeys((*COMPONENTS, "card_margin")),
            "attempts": [],
            "diagnostics": [],
        }
        self.report.update(dict.fromkeys((
            "k_slots", "k_fail_slots", "n_max", "n_pass", "n_fail", "n_evaluated",
            "m_avail_bytes", "m_peak_bytes", "peak_kind", "m_peak_estimate_bytes",
            "alpha_card", "alpha_card_upper", "alpha_card_pass", "alpha_peak",
            "filling_rate", "gpu_name", "t_exec_s", "throughput_cells_s",
            "component_basis", "component_kind", "decomposition_residual_slots",
        )))

    def call(self, operation, **fields):
        request = {
            "schema_version": 1,
            "operation": operation,
            "label": self.args.label,
            "kind": self.args.kind,
            "scope": self.args.scope,
            **fields,
        }
        try:
            process = subprocess.run(
                self.args.adapter, input=json.dumps(request), encoding="utf-8",
                capture_output=True, timeout=self.args.timeout, check=False,
            )
        except subprocess.TimeoutExpired as exc:
            raise BenchmarkError(f"{operation} timed out after {self.args.timeout:g} s.") from exc
        except (OSError, UnicodeError) as exc:
            raise BenchmarkError(f"Could not run or decode adapter: {exc}") from exc
        if process.returncode:
            raise BenchmarkError(
                f"{operation} adapter exited {process.returncode}: {process.stderr[-1000:].strip()}"
            )
        try:
            reply = decode_json(process.stdout)
        except ValueError as exc:
            raise BenchmarkError(
                f"{operation} adapter did not emit a single valid JSON reply."
            ) from exc
        if not isinstance(reply, dict):
            raise BenchmarkError(f"{operation} adapter reply must be a JSON object.")
        if reply.get("status") == "error":
            raise BenchmarkError(f"{operation}: {reply.get('reason', 'unspecified adapter error')}")
        return reply

    def calibrate(self):
        reply = self.call("calibrate")
        if reply.get("status") == "no_gpu" and has_text(reply.get("reason")):
            self.report["diagnostics"].append(reply["reason"])
            return False
        if (
            reply.get("status") != "ready" or reply.get("idle") is not True
            or not has_text(reply.get("device_id")) or not has_text(reply.get("gpu_name"))
            or not positive_int(reply.get("m_avail_bytes"))
            or not has_text(reply.get("calibration_basis"))
        ):
            raise BenchmarkError("Calibration needs idle GPU identity, available bytes and basis.")
        total = reply.get("m_total_bytes")
        if total is not None and (not positive_int(total) or total < reply["m_avail_bytes"]):
            raise BenchmarkError("Calibrated available memory exceeds valid device total.")
        self.device_id = reply["device_id"]
        self.report.update(
            device_id=self.device_id, gpu_name=reply["gpu_name"],
            m_avail_bytes=reply["m_avail_bytes"], m_total_bytes=total,
            calibration_basis=reply["calibration_basis"], environment=reply.get("environment"),
        )
        return True

    def static(self):
        self.report["measurement_mode"] = "static"
        grid = self.grids[self.args.start_index - 1]
        self.report.update(
            grid=grid, n_evaluated=grid["n"], k_slots=grid["k_slots"],
            lower_bound_bytes=grid["k_slots"] * grid["n"] * SLOT_BYTES,
        )
        reply = self.call("static", grid=grid)
        if reply.get("status") == "unavailable" and has_text(reply.get("reason")):
            self.report["status"] = "theory_only"
            self.report["diagnostics"].append(reply["reason"])
            return
        if (
            reply.get("status") != "estimate" or not has_text(reply.get("basis"))
            or not positive_int(reply.get("m_peak_estimate_bytes"))
        ):
            raise BenchmarkError("Static estimate requires a byte count and evidence basis.")
        estimate = reply["m_peak_estimate_bytes"]
        if estimate < self.report["lower_bound_bytes"] and not math.isclose(
            estimate, self.report["lower_bound_bytes"], rel_tol=1e-12
        ):
            self.report.update(
                status="theory_only", static_basis=reply["basis"],
                rejected_static_estimate_bytes=estimate,
            )
            self.report["diagnostics"].append(
                "Static estimate is below the contracted lower bound. Check the IR and scope."
            )
            return
        try:
            attach_components(self.report, reply.get("components"), grid["n"], static=True)
        except BenchmarkError as exc:
            self.report["diagnostics"].append(str(exc))
        self.report.update(
            status="static_estimate", static_basis=reply["basis"],
            m_peak_estimate_bytes=estimate,
        )

    def probe(self, index, *, verify=False, purpose="capacity", timing_samples=0):
        grid = self.grids[index]
        attempt = {"grid": grid, "purpose": purpose, "contract_requested": verify}
        self.report["attempts"].append(attempt)
        try:
            reply = self.call(
                "probe", grid=grid, device_id=self.device_id, purpose=purpose,
                verify_contract=verify, timing_samples=timing_samples,
            )
            if reply.get("device_id") != self.device_id:
                raise BenchmarkError("Probe device differs from calibrated device.")
            status = reply.get("status")
            if status == "pass" and reply.get("synchronized") is True:
                if verify:
                    attempt["physical_checks"] = check_contract(reply.get("contract"))
                    attempt["contract_verified"] = True
            elif status == "oom" and has_text(reply.get("oom_reason")):
                attempt["reason"] = reply["oom_reason"]
            else:
                raise BenchmarkError("Probe lacks a synchronized pass or a recognized GPU OOM.")
            if purpose == "capacity":
                for previous_index, previous_status in self.outcomes.items():
                    if previous_status != status and (
                        (status == "pass" and previous_index <= index)
                        or (status == "oom" and previous_index >= index)
                    ):
                        raise BenchmarkError("Observed PASS/OOM outcomes conflict across probes.")
                self.outcomes[index] = status
        except BenchmarkError as exc:
            attempt.update(status="error", reason=str(exc))
            raise
        attempt["status"] = status
        return reply

    def bracket(self):
        start = self.args.start_index - 1
        last = len(self.grids) - 1
        if self.probe(start, verify=True)["status"] == "oom":
            if start == 0 or self.probe(0, verify=True)["status"] == "oom":
                return None, 0, "below_grid_family"
            lo, hi = 0, start
        else:
            lo, hi = start, None
            while lo < last:
                candidate = min(2 * (lo + 1) - 1, last)
                if self.probe(candidate)["status"] == "oom":
                    hi = candidate
                    break
                lo = candidate
            if hi is None:
                return lo, None, "grid_limit"
        while hi - lo > 1 and self.gap(lo, hi) > 0.05:
            middle = (lo + hi) // 2
            if self.probe(middle)["status"] == "oom":
                hi = middle
            else:
                lo = middle
        reason = "relative_gap" if self.gap(lo, hi) <= 0.05 else "adjacent_shapes"
        return lo, hi, reason

    def gap(self, lo, hi):
        n_pass, n_fail = self.grids[lo]["n"], self.grids[hi]["n"]
        return (n_fail - n_pass) / n_pass

    def record_peak(self, reply, grid):
        peak = read_peak(reply)
        if peak is None:
            return
        self.report.update(
            m_peak_bytes=peak["bytes"], peak_kind=peak["kind"], peak_evidence=peak,
            alpha_peak=None, filling_rate=None, filling_identity_matches=None,
        )
        if is_active_peak(peak):
            alpha = grid["k_slots"] * grid["n"] * SLOT_BYTES / peak["bytes"]
            if alpha > 1 and not math.isclose(alpha, 1.0, rel_tol=1e-12):
                self.report["diagnostics"].append(
                    "Active peak is below the theoretical minimum. Check scope and trace coverage."
                )
                return
            self.report["alpha_peak"] = alpha
            if self.report.get("n_max") == grid["n"]:
                filling = peak["bytes"] / self.report["m_avail_bytes"]
                self.report["filling_rate"] = filling
                self.report["filling_identity_matches"] = math.isclose(
                    self.report["alpha_card"], alpha * filling, rel_tol=1e-12
                )
                if filling > 1:
                    self.report["diagnostics"].append(
                        "Active peak exceeds the calibrated budget. Verify allocator mode and baseline."
                    )

    def supplemental_measurements(self, lo, capacity_reply):
        grid = self.grids[lo]
        components_reply = capacity_reply
        try:
            self.record_peak(capacity_reply, grid)
        except BenchmarkError as exc:
            self.report["diagnostics"].append(str(exc))
        if self.args.active_peak:
            try:
                reply = self.probe(lo, verify=True, purpose="active_peak")
                if reply["status"] != "pass" or not is_active_peak(read_peak(reply)):
                    raise BenchmarkError("No coverage-qualified, baseline-subtracted active peak.")
                self.report["capacity_peak_evidence"] = self.report.get("peak_evidence")
                self.record_peak(reply, grid)
                if reply.get("components") is not None or capacity_reply.get("components") is None:
                    components_reply = reply
            except BenchmarkError as exc:
                self.report["diagnostics"].append(f"Active-peak run: {exc}")
        try:
            peak = read_peak(components_reply)
            attach_components(
                self.report, components_reply.get("components"), grid["n"],
                same_run_peak=peak["bytes"] if (
                    is_active_peak(peak) and peak["bytes"] >= self.report["lower_bound_bytes"]
                ) else None,
            )
        except BenchmarkError as exc:
            self.report["diagnostics"].append(str(exc))
        if self.args.timing_samples:
            medians = []
            try:
                for _ in range(self.args.timing_rounds):
                    reply = self.probe(lo, purpose="timing", timing_samples=self.args.timing_samples)
                    samples = reply.get("timing_seconds")
                    if (
                        reply["status"] != "pass" or not isinstance(samples, list)
                        or len(samples) != self.args.timing_samples or not all(
                            positive_number(sample) for sample in samples
                        ) or reply.get("timing_evidence") != "resident_warmed_synchronized"
                    ):
                        raise BenchmarkError("Timing run lacks the requested synchronized samples.")
                    medians.append(statistics.median(samples))
                    self.report["attempts"][-1]["timing_seconds"] = samples
                t_exec = statistics.median(medians)
                self.report.update(
                    timing_round_medians_s=medians, t_exec_s=t_exec,
                    throughput_cells_s=grid["n"] / t_exec,
                )
            except BenchmarkError as exc:
                self.report["diagnostics"].append(f"Steady timing: {exc}")

    def run(self):
        if self.args.static or not self.calibrate():
            self.static()
            return
        lo, hi, reason = self.bracket()
        self.report["stopping_reason"] = reason
        capacity_reply = None
        for _ in range(self.args.confirmations):
            if lo is not None:
                capacity_reply = self.probe(lo, verify=True)
            if hi is not None:
                self.probe(hi)
        if hi is not None:
            fail = self.grids[hi]
            self.report.update(n_fail=fail["n"], k_fail_slots=fail["k_slots"], fail_grid=fail)
        if lo is None:
            self.report["status"] = "left_censored"
            return
        passed = self.grids[lo]
        n = passed["n"]
        budget = self.report["m_avail_bytes"]
        lower_bytes = n * SLOT_BYTES * passed["k_slots"]
        alpha = lower_bytes / budget
        if alpha > 1 and not math.isclose(alpha, 1.0, rel_tol=1e-12):
            raise BenchmarkError("Verified pass exceeds the theoretical card budget. Recheck K and calibration.")
        self.report.update(
            pass_grid=passed, n_pass=n, n_evaluated=n, k_slots=passed["k_slots"],
            lower_bound_bytes=lower_bytes, alpha_card_pass=alpha,
        )
        if hi is None:
            self.report["status"] = "right_censored"
        else:
            bounds = [g["n"] * SLOT_BYTES * g["k_slots"] / budget for g in self.grids[lo:hi + 1]]
            self.report.update(
                status="bracketed", n_max=n, alpha_card=alpha, relative_gap=self.gap(lo, hi),
                alpha_at_oom_endpoint=bounds[-1],
            )
            if all(a <= b for a, b in zip(bounds, bounds[1:])):
                self.report["alpha_card_upper"] = bounds[-1]
            else:
                self.report["diagnostics"].append(
                    "K(N) - N is nonmonotone within the bracket. Omit the efficiency whisker."
                )
        self.supplemental_measurements(lo, capacity_reply)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__.splitlines()[0],
        epilog="See the script docstring for the JSON adapter protocol.",
    )
    parser.add_argument("--label", required=True)
    parser.add_argument("--kind", choices=("operator", "algorithm"), required=True)
    parser.add_argument("--scope", choices=("data", "module"), required=True)
    parser.add_argument(
        "--precision", choices=("fp32", "fp64", "mixed", "other", "unknown"),
        default="unknown", help="Verified solver precision for this configuration (default unknown).",
    )
    parser.add_argument("--precision-details", help="Describe field and arithmetic dtypes where useful.")
    parser.add_argument("--precision-source", help="Evidence for precision, such as source or compiled IR.")
    parser.add_argument("--k-slots", type=float)
    parser.add_argument("--grid-file", type=Path)
    parser.add_argument("--max-k", type=int, default=256, help="Final k in N=(8k)^3 (default 256).")
    parser.add_argument("--start-index", type=int, default=1, help="One-based starting grid index.")
    parser.add_argument("--timeout", type=float, default=300.0, help="Per-child timeout in seconds.")
    parser.add_argument("--confirmations", type=int, default=3, help="Fresh runs per endpoint after search.")
    parser.add_argument("--static", action="store_true", help="Request a static estimate and skip calibration.")
    parser.add_argument("--active-peak", action="store_true", help="Run a separate unreserved active-peak probe.")
    parser.add_argument("--timing-samples", type=int, default=0, help="Samples per independent timing run.")
    parser.add_argument("--timing-rounds", type=int, default=3)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("adapter", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if args.adapter and args.adapter[0] == "--":
        args.adapter.pop(0)
    if not args.adapter or not has_text(args.label):
        parser.error("Supply a nonempty label and an adapter command after --.")
    if (
        args.max_k < 1 or args.confirmations < 2 or not positive_number(args.timeout)
        or args.timing_samples < 0 or args.timing_samples == 1
        or (args.timing_samples and args.timing_rounds < 2)
    ):
        parser.error("Require positive max-k and timeout, at least two confirmations, "
                     "and at least two samples and rounds when timing is enabled.")
    try:
        grids = load_grids(args)
    except (OSError, ValueError, OverflowError) as exc:
        parser.error(str(exc))
    if not 1 <= args.start_index <= len(grids):
        parser.error("--start-index is outside the grid family.")
    experiment = Experiment(args, grids)
    try:
        experiment.run()
    except BenchmarkError as exc:
        experiment.report["status"] = "inconclusive"
        experiment.report["diagnostics"].append(str(exc))
    try:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(experiment.report, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(f"{experiment.report['status']}: {args.output}")
    return 2 if experiment.report["status"] == "inconclusive" else 0


if __name__ == "__main__":
    raise SystemExit(main())

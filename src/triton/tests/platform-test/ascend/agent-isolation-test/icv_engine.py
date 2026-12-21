"""
icv_engine.py — Static code analysis engine for ICV (Integration Contract Validation).

Implements "静态代码比对法": extracts JIT/AOT/Dispatch signatures and compares them.
Does NOT require an LLM API key — all analysis is deterministic regex/parse logic.
"""

import re
from typing import Any, Dict, List, Optional, Tuple


# ---------------------------------------------------------------------------
# JIT signature extraction
# ---------------------------------------------------------------------------

def _strip_comments(s: str) -> str:
    """Strip Python inline comments from a string (single-line # comments)."""
    lines = s.splitlines()
    clean = []
    for line in lines:
        # Remove # comment, but not inside strings (simple heuristic: no string support)
        idx = line.find('#')
        if idx >= 0:
            line = line[:idx]
        clean.append(line)
    return '\n'.join(clean)


def _extract_jit_kernels(content: str) -> List[Dict]:
    """
    Extract kernel-like signatures from Python source.

    Primary mode: all @triton.jit / @kaldi_jit kernel signatures.
    Fallback mode: plain `def *_npu(...)` entrypoints for NPU-native modules
    that do not expose Triton JIT kernels directly.

    Returns list of dicts: {name, params, constexpr_params, raw_sig}
    """
    # Strip comments first to avoid ) inside # comment lines confusing the parser
    content_clean = _strip_comments(content)
    kernels = []

    def _build_kernel_dict(name: str, raw_params: str) -> Dict:
        params = []
        constexpr_params = []
        for p in re.split(r',', raw_params):
            p = p.strip()
            if not p:
                continue
            # Remove type annotations
            p_name = re.sub(r'\s*:.*', '', p).strip()
            p_type = ''
            if ':' in p:
                p_type = p.split(':', 1)[1].strip()
            params.append({"name": p_name, "type": p_type})
            if 'constexpr' in p_type or 'tl.constexpr' in p_type:
                constexpr_params.append(p_name)
        return {
            "name": name,
            "params": params,
            "constexpr_params": constexpr_params,
            "runtime_params": [p for p in params if p["name"] not in constexpr_params],
            "raw_sig": f"def {name}({', '.join(p['name'] for p in params)})"
        }

    # Match @triton.jit, @triton.jit(...), @kaldi_jit, or @kaldi_jit(...)
    # followed by def kernel_name(params).
    pattern = re.compile(
        r'@(?:triton\.jit|kaldi_jit)(?:\s*\([^)]*\))?\s*\ndef\s+(\w+)\s*\(([^)]*)\)',
        re.MULTILINE | re.DOTALL
    )
    for m in pattern.finditer(content_clean):
        name = m.group(1)
        raw_params = m.group(2)
        entry = _build_kernel_dict(name, raw_params)
        entry["source_kind"] = "triton_jit"
        kernels.append(entry)

    if kernels:
        return kernels

    # Fallback: NPU-native modules may expose plain Python entrypoints ending in _npu.
    npu_pattern = re.compile(
        r'^\s*def\s+(\w+_npu)\s*\(([^)]*)\)\s*:',
        re.MULTILINE | re.DOTALL
    )
    for m in npu_pattern.finditer(content_clean):
        name = m.group(1)
        raw_params = m.group(2)
        entry = _build_kernel_dict(name, raw_params)
        entry["source_kind"] = "npu_native"
        kernels.append(entry)
    return kernels


def _extract_mask_usage(content: str, kernel_name: str) -> Optional[str]:
    """Extract the mask= expression used in tl.load within the kernel."""
    # Find kernel body
    m = re.search(r'def\s+' + re.escape(kernel_name) + r'\s*\([^)]*\):(.*?)(?=\ndef |\Z)',
                  content, re.DOTALL)
    if not m:
        return None
    body = m.group(1)
    mask_m = re.search(r'tl\.load\s*\([^)]*mask\s*=([^,)]+)', body)
    if mask_m:
        return mask_m.group(1).strip()
    return None


def _has_bare_return(content: str, kernel_name: str) -> bool:
    """Check if a JIT kernel contains a bare 'return' (Triton 3.0 violation)."""
    m = re.search(r'def\s+' + re.escape(kernel_name) + r'\s*\([^)]*\):(.*?)(?=\ndef |\Z)',
                  content, re.DOTALL)
    if not m:
        return False
    body = m.group(1)
    return bool(re.search(r'\breturn\b', body))


# ---------------------------------------------------------------------------
# AOT header signature extraction
# ---------------------------------------------------------------------------

def _strip_c_comments(s: str) -> str:
    """Strip C/C++ // line comments from a string."""
    lines = []
    for line in s.splitlines():
        idx = line.find('//')
        if idx >= 0:
            line = line[:idx]
        lines.append(line)
    return '\n'.join(lines)


def _extract_aot_signatures(content: str) -> List[Dict]:
    """
    Extract C function signatures from generated .h file.
    Returns list of dicts: {name, return_type, params, raw_sig}
    """
    # Strip // comments to avoid ) inside comments breaking the regex
    content = _strip_c_comments(content)
    sigs = []
    # Match: void func_name(type param, ..., CUstream stream);
    pattern = re.compile(
        r'(void\s+(\w+)\s*\(([^)]*)\)\s*;)',
        re.MULTILINE
    )
    for m in pattern.finditer(content):
        raw_sig = m.group(1).strip()
        name = m.group(2)
        if name.endswith('_init'):
            continue  # skip _init functions
        raw_params = m.group(3)
        params = []
        for p in re.split(r',', raw_params):
            p = p.strip()
            if not p:
                continue
            params.append(p)
        sigs.append({
            "name": name,
            "return_type": "void",
            "params": params,
            "has_stream": any('CUstream' in p for p in params),
            "raw_sig": raw_sig
        })
    return sigs


# ---------------------------------------------------------------------------
# Dispatch extraction
# ---------------------------------------------------------------------------

def _extract_dispatch_calls(content: str, macro: str, aot_func_names: List[str]) -> List[Dict]:
    """
    Find dispatch calls within #if defined(HAVE_TRITON_* | HAVE_NPU_*) blocks.
    Handles multi-line calls (joined until semicolon).
    Returns list of dicts: {func_name, raw_call, line_no, args}
    """
    calls = []
    lines = content.splitlines()

    in_block = False
    block_depth = 0

    i = 0
    while i < len(lines):
        line = lines[i]
        lineno = i + 1
        stripped = line.strip()

        # Match: #if defined(MACRO), #ifdef MACRO, or #elif defined(MACRO)
        if re.search(r'#\s*(if|elif)(def)?\s+defined\s*\(\s*' + re.escape(macro) + r'\s*\)', stripped):
            in_block = True
            block_depth = 1
            i += 1
            continue

        if in_block:
            if re.search(r'^\s*#\s*if(def|ndef)?\s+', line):
                block_depth += 1
            elif re.search(r'^\s*#\s*endif', line):
                block_depth -= 1
                if block_depth == 0:
                    in_block = False
            elif re.search(r'^\s*#\s*el(se|if)', line):
                # #elif or #else: stay in block at same depth
                pass
            else:
                # Look for function calls matching known AOT functions
                for func in aot_func_names:
                    if func in stripped:
                        # Collect multi-line call: join until we find a semicolon
                        call_lines = [stripped]
                        j = i + 1
                        while j < len(lines) and ';' not in call_lines[-1]:
                            call_lines.append(lines[j].strip())
                            j += 1
                        full_call = ' '.join(call_lines)
                        # Extract arguments from full multi-line call
                        m = re.search(re.escape(func) + r'\s*\(([^;]*)\)', full_call)
                        args_raw = m.group(1).strip() if m else ''
                        # Split on commas not inside nested parens
                        depth = 0
                        current = ''
                        arg_list = []
                        for ch in args_raw:
                            if ch == '(':
                                depth += 1
                                current += ch
                            elif ch == ')':
                                depth -= 1
                                current += ch
                            elif ch == ',' and depth == 0:
                                arg_list.append(current.strip())
                                current = ''
                            else:
                                current += ch
                        if current.strip():
                            arg_list.append(current.strip())
                        calls.append({
                            "func_name": func,
                            "raw_call": full_call[:120],  # truncate for readability
                            "line_no": lineno,
                            "args": arg_list
                        })
        i += 1

    return calls


# ---------------------------------------------------------------------------
# ICV comparison logic
# ---------------------------------------------------------------------------

def _compare_kernel(
    jit_kernel: Dict,
    aot_sig: Optional[Dict],
    dispatch_calls: List[Dict],
    macro: str = "UNKNOWN",
    hidden_jit_params: List[str] = None,
    aot_extra_params: List[str] = None
) -> Dict:
    """
    Compare one JIT kernel against its AOT signature and dispatch calls.
    Returns a structured result dict.
    """
    issues = []
    verdict = "PASS"

    if aot_sig is None:
        issues.append({"severity": "ERROR", "msg": "AOT C signature not found in generated .h"})
        verdict = "FAIL"
    else:
        # Compare runtime param count
        jit_runtime = jit_kernel["runtime_params"]
        # Subtract hidden JIT params (intentionally omitted from AOT C interface)
        hidden_set = set(hidden_jit_params or [])
        effective_jit_runtime = [p for p in jit_runtime if p["name"] not in hidden_set]

        aot_params = aot_sig["params"]
        # AOT has stream at end
        aot_data_params = [p for p in aot_params if 'CUstream' not in p]

        jit_count = len(effective_jit_runtime)
        # Subtract intentional AOT-only grid-dimension params from aot count
        aot_extra_count = len(aot_extra_params) if aot_extra_params else 0
        aot_count = len(aot_data_params) - aot_extra_count

        if jit_count != aot_count:
            if aot_count > jit_count:
                # AOT has more params than JIT: common pattern for grid-dimension params
                # (e.g. num_frames, num_lanes passed to AOT C wrapper but not in JIT kernel)
                # Downgrade to WARN rather than FAIL
                issues.append({
                    "severity": "WARN",
                    "msg": (
                        f"AOT has {aot_count - jit_count} extra param(s) vs JIT "
                        f"(JIT={jit_count}, AOT={aot_count}). "
                        "Likely grid-dimension params or constexpr-exposed-as-runtime "
                        "— AOT regeneration needed."
                    )
                })
                if verdict == "PASS":
                    verdict = "WARN"
            else:
                # JIT has MORE params than AOT: likely a real mismatch
                issues.append({
                    "severity": "ERROR",
                    "msg": f"Parameter count mismatch: JIT runtime={jit_count}, AOT data={aot_count} (JIT has more params — check AOT generation)"
                })
                verdict = "FAIL"

        # NPU doesn't require CUstream parameter, Triton does
        if "NPU" not in macro.upper() and not aot_sig["has_stream"]:
            issues.append({
                "severity": "ERROR",
                "msg": "AOT C signature missing CUstream parameter"
            })
            verdict = "FAIL"

    if not dispatch_calls:
        issues.append({
            "severity": "WARN",
            "msg": f"No dispatch call found in #if defined({macro}) block"
        })
        if verdict == "PASS":
            verdict = "WARN"
    else:
        # Check that dispatch passes nullptr as stream (Triton only; NPU doesn't have stream param)
        if "TRITON" in macro.upper():
            for dc in dispatch_calls:
                if dc["args"] and dc["args"][-1] not in ("nullptr", "NULL", "0"):
                    issues.append({
                        "severity": "WARN",
                        "msg": f"Dispatch stream arg is '{dc['args'][-1]}', expected nullptr"
                    })
                    if verdict == "PASS":
                        verdict = "WARN"

    # Check for bare return only on Triton JIT kernels.
    return_violation = jit_kernel.get("has_bare_return", False)
    if (
        return_violation
        and jit_kernel.get("source_kind", "triton_jit") == "triton_jit"
        and "NPU" not in macro.upper()
    ):
        issues.append({
            "severity": "ERROR",
            "msg": "JIT kernel contains bare 'return' (Triton 3.0 violation)"
        })
        verdict = "FAIL"

    return {
        "kernel": jit_kernel["name"],
        "jit_sig": jit_kernel["raw_sig"],
        "jit_runtime_count": len(jit_kernel["runtime_params"]),
        "jit_constexpr": jit_kernel["constexpr_params"],
        "aot_sig": aot_sig["raw_sig"] if aot_sig else None,
        "dispatch_calls": [dc["raw_call"] for dc in dispatch_calls],
        "dispatch_lines": [dc["line_no"] for dc in dispatch_calls],
        "issues": issues,
        "verdict": verdict
    }


# ---------------------------------------------------------------------------
# Main ICV runner
# ---------------------------------------------------------------------------

def run_icv(resolved: Dict) -> Dict:
    """
    Run ICV on a resolved module (output of file_resolver.resolve_module).
    Returns structured ICV result dict.
    """
    mod = resolved["module"]
    macro = mod.get("have_npu_macro") or mod.get("have_triton_macro", "UNKNOWN_MACRO")
    warnings = list(resolved["warnings"])

    # --- Parse JIT kernels ---
    jit_kernels = []
    for jit_file in resolved["jit"]:
        if not jit_file["missing"]:
            ks = _extract_jit_kernels(jit_file["content"])
            for k in ks:
                k["has_bare_return"] = (
                    _has_bare_return(jit_file["content"], k["name"])
                    if k.get("source_kind", "triton_jit") == "triton_jit"
                    else False
                )
                k["_source_file"] = jit_file["path"]
            jit_kernels.extend(ks)

    if not jit_kernels:
        return {
            "module_id": mod["id"],
            "label": mod["label"],
            "macro": macro,
            "kernel_results": [],
            "overall_verdict": "FAIL",
            "summary": "No JIT kernels found — JIT file missing or empty",
            "warnings": warnings
        }

    # --- Parse AOT signatures ---
    aot_sigs = []
    for h_file in resolved["generated_h"]:
        if not h_file["missing"]:
            aot_sigs.extend(_extract_aot_signatures(h_file["content"]))

    aot_by_name = {s["name"]: s for s in aot_sigs}

    # --- Parse Dispatch ---
    dispatch_content_all = ""
    for df in resolved["dispatch"]:
        if not df["missing"]:
            dispatch_content_all += df["content"] + "\n"

    aot_func_names = list(aot_by_name.keys())

    # --- Skip kernels intentionally excluded from this module's AOT ---
    excluded = set(mod.get("excluded_kernels_from_aot", []))
    excluded_notes = mod.get("excluded_kernels_notes", {})
    excluded_results = []
    for name in excluded:
        excluded_results.append({
            "kernel": name,
            "jit_sig": "(excluded from AOT — see excluded_kernels_notes)",
            "jit_runtime_count": 0,
            "jit_constexpr": [],
            "aot_sig": f"Intentionally omitted: {excluded_notes.get(name, 'see modules.json')}",
            "dispatch_calls": [],
            "dispatch_lines": [],
            "issues": [{"severity": "INFO", "msg": excluded_notes.get(name, "Intentionally excluded from this module's AOT")}],
            "verdict": "SKIP"
        })

    # --- Get per-kernel hidden JIT params (intentionally omitted from AOT C interface) ---
    aot_hidden = mod.get("aot_hidden_jit_params", {})

    # --- Get per-kernel extra AOT-only params (grid-dimension params not in JIT) ---
    aot_extra = mod.get("aot_extra_params", {})

    # --- One-to-many JIT→AOT mapping for typed variants (e.g. A6 compress) ---
    # modules.json can specify:
    #   "aot_alt_names": {"jit_kernel_name": ["triton_fn_type1", "triton_fn_type2", ...]}
    # When present, ICV checks that at least one typed variant exists in .h and has
    # dispatch calls, then reports a single PASS/WARN/FAIL per JIT kernel.
    aot_alt_names = mod.get("aot_alt_names", {})

    # --- Compare each kernel ---
    kernel_results = []
    for jk in jit_kernels:
        if jk["name"] in excluded:
            continue

        # Check if this kernel has an explicit one-to-many AOT mapping
        if jk["name"] in aot_alt_names:
            alt_list = aot_alt_names[jk["name"]]
            # Verify all expected typed variants exist in .h
            missing_variants = [n for n in alt_list if n not in aot_by_name]
            present_variants = [n for n in alt_list if n in aot_by_name]
            # Collect dispatch calls across all variants
            all_dc = []
            for vname in present_variants:
                all_dc.extend(_extract_dispatch_calls(dispatch_content_all, macro, [vname]))
            # Build a synthetic aot_sig from the first present variant (for display)
            first_sig = aot_by_name.get(present_variants[0]) if present_variants else None
            issues = []
            verdict = "PASS"
            if missing_variants:
                issues.append({
                    "severity": "ERROR",
                    "msg": f"Missing typed AOT variants in .h: {missing_variants}"
                })
                verdict = "FAIL"
            if not all_dc:
                issues.append({
                    "severity": "WARN",
                    "msg": f"No dispatch calls found for any typed variant ({alt_list[:2]}...)"
                })
                if verdict == "PASS":
                    verdict = "WARN"
            if "NPU" not in macro.upper():
                if first_sig and not any(s.get("has_stream") for s in [aot_by_name[n] for n in present_variants]):
                    issues.append({
                        "severity": "ERROR",
                        "msg": "No typed AOT variant has CUstream parameter"
                    })
                    verdict = "FAIL"
            kernel_results.append({
                "kernel": jk["name"],
                "jit_sig": jk["raw_sig"],
                "jit_runtime_count": len(jk["runtime_params"]),
                "jit_constexpr": jk["constexpr_params"],
                "aot_sig": (f"[{len(alt_list)} typed variants] "
                            + (first_sig["raw_sig"] if first_sig else "N/A")
                            + f"  ... and {len(alt_list)-1} more"),
                "dispatch_calls": [dc["raw_call"] for dc in all_dc[:4]],
                "dispatch_lines": [dc["line_no"] for dc in all_dc[:4]],
                "issues": issues,
                "verdict": verdict
            })
            continue

        # Map JIT-like kernel name → AOT C function name.
        # Convention: strip the JIT-specific suffix and prepend platform prefix.
        # If JIT name has no _f32 suffix, the AOT function adds it.
        # Examples:
        #   sigmoid_kernel_f32     → triton_sigmoid_f32  or  npu_sigmoid_f32
        #   copy_col_from_mat_fd_kernel → triton_copy_col_from_mat_fd_f32
        #   chain_hmm_forward_npu  → npu_chain_hmm_forward_f32

        # Determine platform prefix from macro name
        if "NPU" in macro.upper():
            prefix = "npu"
        else:
            prefix = "triton"

        base = re.sub(r'(_kernel|_npu)(_f32)?$', '', jk["name"])
        # Try with _f32 suffix first (covers kernels without it in JIT name)
        aot_name = f"{prefix}_{base}_f32"
        if aot_name not in aot_by_name:
            # Try without adding _f32 (covers kernels already ending in _f32 in JIT name)
            aot_name_alt = f"{prefix}_{base}"
            if aot_name_alt in aot_by_name:
                aot_name = aot_name_alt
        aot_sig = aot_by_name.get(aot_name)

        # Find dispatch calls for this AOT function
        dc = []
        if aot_name in aot_func_names:
            dc = _extract_dispatch_calls(dispatch_content_all, macro, [aot_name])

        # Adjust JIT runtime count for documented hidden params
        hidden = aot_hidden.get(jk["name"], [])
        # Adjust AOT count for intentional grid-dimension extra params
        extra = aot_extra.get(jk["name"], [])
        result = _compare_kernel(jk, aot_sig, dc, macro,
                                 hidden_jit_params=hidden,
                                 aot_extra_params=extra)
        kernel_results.append(result)

    # Merge in excluded (SKIP) entries for completeness
    all_results = kernel_results + excluded_results

    # --- Compute overall verdict ---
    verdicts = [r["verdict"] for r in kernel_results]
    if "FAIL" in verdicts:
        overall = "FAIL"
    elif "WARN" in verdicts:
        overall = "WARN"
    else:
        overall = "PASS"

    pass_count = verdicts.count("PASS")
    warn_count = verdicts.count("WARN")
    fail_count = verdicts.count("FAIL")

    skip_count = len(excluded_results)
    return {
        "module_id": mod["id"],
        "label": mod["label"],
        "macro": macro,
        "kernel_results": all_results,
        "overall_verdict": overall,
        "summary": (
            f"{pass_count} PASS, {warn_count} WARN, {fail_count} FAIL"
            + (f", {skip_count} SKIP" if skip_count else "")
            + f" out of {len(kernel_results)} kernels"
        ),
        "icv_scope": mod.get("icv_scope", ""),
        "warnings": warnings
    }

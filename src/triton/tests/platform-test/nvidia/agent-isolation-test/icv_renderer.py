"""
icv_renderer.py — Render ICV result dict to markdown report.
"""

from datetime import date
from typing import Dict


def render_icv_report(icv_result: Dict, project: str = "kaldi") -> str:
    today = date.today().isoformat()
    mod_id = icv_result["module_id"]
    label = icv_result["label"]
    macro = icv_result["macro"]
    overall = icv_result["overall_verdict"]
    summary = icv_result["summary"]
    scope = icv_result.get("icv_scope", "")
    kernel_results = icv_result["kernel_results"]
    warnings = icv_result.get("warnings", [])

    verdict_icon = {"PASS": "✅", "WARN": "⚠️", "FAIL": "❌"}.get(overall, "?")

    lines = []
    lines.append(f"# ICV 报告：{project}/{label}")
    lines.append("")
    lines.append(f"**日期**：{today}")
    lines.append(f"**模块**：{label}")
    lines.append(f"**校验范围**：{scope}")
    lines.append(f"**执行方式**：静态代码比对法（agent-isolation-test/icv_engine.py）")
    lines.append(f"**整体 ICV 结论**：{verdict_icon} **{overall}**")
    lines.append(f"**摘要**：{summary}")
    lines.append("")
    lines.append("---")
    lines.append("")
    lines.append("## 覆盖状态总览")
    lines.append("")
    lines.append("| Kernel | 结论 | 说明 |")
    lines.append("|--------|------|------|")
    for r in kernel_results:
        icon = {"PASS": "✅", "WARN": "⚠️", "FAIL": "❌"}.get(r["verdict"], "?")
        issues_summary = "; ".join(i["msg"] for i in r["issues"]) if r["issues"] else "—"
        lines.append(f"| `{r['kernel']}` | {icon} {r['verdict']} | {issues_summary} |")
    lines.append("")
    lines.append("---")
    lines.append("")

    lines.append("## 逐 Kernel ICV")
    lines.append("")

    for r in kernel_results:
        icon = {"PASS": "✅", "WARN": "⚠️", "FAIL": "❌"}.get(r["verdict"], "?")
        lines.append(f"### `{r['kernel']}`")
        lines.append("")
        lines.append("| 层 | 签名 |")
        lines.append("|----|------|")
        lines.append(f"| JIT | `{r['jit_sig']}` |")
        if r["aot_sig"]:
            lines.append(f"| AOT C | `{r['aot_sig']}` |")
        else:
            lines.append("| AOT C | ❌ 未找到 |")
        if r["dispatch_calls"]:
            for dc in r["dispatch_calls"]:
                lines.append(f"| Dispatch | `{dc}` |")
        else:
            lines.append("| Dispatch | ⚠️ 未在 HAVE_TRITON 块中找到 |")
        lines.append("")
        if r["jit_constexpr"]:
            lines.append(f"- constexpr 参数（不计入 C 接口）：{', '.join(r['jit_constexpr'])}")
        lines.append(f"- 运行时参数数量：JIT={r['jit_runtime_count']}")
        if r["dispatch_lines"]:
            lines.append(f"- Dispatch 行号：{r['dispatch_lines']}")
        if r["issues"]:
            for iss in r["issues"]:
                sev_icon = "❌" if iss["severity"] == "ERROR" else "⚠️"
                lines.append(f"- {sev_icon} {iss['msg']}")
        lines.append("")
        lines.append(f"**结论**：{icon} {r['verdict']}")
        lines.append("")
        lines.append("---")
        lines.append("")

    if warnings:
        lines.append("## 文件缺失警告")
        lines.append("")
        for w in warnings:
            lines.append(f"- `{w}`")
        lines.append("")
        lines.append("---")
        lines.append("")

    lines.append("## ICV 质量指标总结")
    lines.append("")
    pass_count = sum(1 for r in kernel_results if r["verdict"] == "PASS")
    lines.append(f"**完整性**：{pass_count}/{len(kernel_results)} kernel 三步齐全")
    lines.append(f"**整体结论**：{verdict_icon} **{overall}**")
    lines.append("")
    if overall in ("WARN", "FAIL"):
        lines.append("**集成测试状态**：⚠️ 待 GPU 环境执行")
    lines.append(f"**icv_verdict**：{verdict_icon} {overall}")
    lines.append("")

    return "\n".join(lines)

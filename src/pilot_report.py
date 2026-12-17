"""Pilot report rendered from saved metrics, so the numbers are not retyped."""

from __future__ import annotations

from typing import Any


def _fmt(value: Any, digits: int = 3) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def _pct(value: Any) -> str:
    if value is None:
        return "n/a"
    return f"{100 * float(value):.1f}%"


def render_pilot_report(payload: dict[str, Any]) -> str:
    retrieval = payload["retrieval"]
    reader = payload.get("reader")
    lines = [
        "# Pilot report",
        "",
        "This report covers Phases 0–2 only. Uncertainty estimators were not fit, no retry threshold was chosen, and the held-out evaluation split was not run. Negative or incomplete findings are part of the result.",
        "",
        "## What was executed",
        "",
        f"- Run id: `{payload['run_id']}`.",
        f"- Seed: `{payload['seed']}`.",
        f"- Dataset revision: `{payload['dataset_revision']}`.",
        f"- Retrieval depth: {payload['depth']}. Evidence policy for the sequential reader: `{payload['evidence_policy']}`.",
        f"- Selected retrieval method for reader systems, using only the development split and gold-bridge sub-questions: `{retrieval['selected_method']}`.",
        f"- Selection rule: {retrieval['selection_rule']}.",
        "",
        "Gold-bridge retrieval measures whether the retriever can find the annotated paragraph when earlier annotated answers are already known. It is not the retrieval that the normal sequential system performs.",
        "",
        "## Retrieval comparison",
        "",
        _retrieval_table(retrieval),
        "",
        retrieval.get("selection_note", ""),
        "",
        "## Reader pilot",
        "",
    ]
    if not reader:
        lines.extend(
            [
                "The generative reader was not run. No answer accuracy, oracle diagnostic, or tokens-per-second figure is available, and none is imputed.",
                "",
                f"Reason: {payload.get('reader_status', 'not requested')}.",
                "",
            ]
        )
    else:
        lines.extend(_reader_sections(reader))
    lines.extend(
        [
            "## Acceptance checks",
            "",
            _acceptance(payload),
            "",
            "## Computational estimate",
            "",
            payload.get("compute_note", "No reader timing was recorded."),
            "",
            "## Recommendation before uncertainty estimation",
            "",
            payload.get("recommendation", ""),
            "",
        ]
    )
    return "\n".join(lines)


def _retrieval_table(retrieval: dict[str, Any]) -> str:
    lines = [
        "| Split | Method | Hop-1 recall@k | Hop-2 recall@k | Mean hop recall@k | Single-step all-support recall@k |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for split, methods in retrieval["by_split"].items():
        for method, metrics in methods.items():
            lines.append(
                "| "
                + " | ".join(
                    [
                        split,
                        method,
                        _fmt(metrics.get("hop1_recall")),
                        _fmt(metrics.get("hop2_recall")),
                        _fmt(metrics.get("mean_hop_recall")),
                        _fmt(metrics.get("single_step_recall_all")),
                    ]
                )
                + " |"
            )
    return "\n".join(lines)


def _reader_sections(reader: dict[str, Any]) -> list[str]:
    lines = [
        f"- Reader: `{reader['model_id']}` revision `{reader.get('model_revision')}`, quantization `{reader.get('quantization')}`.",
        f"- Prompt `{reader.get('prompt_version')}`, decomposition rendering `{reader.get('render_version')}`, greedy decoding.",
        f"- Questions completed: {reader['n_questions']}. Gold-leak flags: {reader['n_leak_flags']}.",
        f"- Peak GPU memory: {_fmt(reader.get('peak_gpu_mib'), 1)} MiB. Mean generation time: {_fmt(reader.get('seconds_per_generation'), 2)} seconds.",
        "",
        "| System | Final EM | Final F1 | Hop-1 EM | Hop-1 F1 | Hop-2 support recall | Abstentions | Parse failures |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, metrics in reader["systems"].items():
        lines.append(
            "| "
            + " | ".join(
                [
                    name,
                    _pct(metrics.get("final_em")),
                    _fmt(metrics.get("final_f1")),
                    _pct(metrics.get("hop1_em")),
                    _fmt(metrics.get("hop1_f1")),
                    _fmt(metrics.get("hop2_support_recall")),
                    _fmt(metrics.get("abstentions"), 0),
                    _fmt(metrics.get("parse_failures"), 0),
                ]
            )
            + " |"
        )
    lines.extend(["", "### Hop-level outcome categories", ""])
    lines.append("These are operational proxies. They are not yet a manual error taxonomy.")
    lines.append("")
    lines.append("| System | Hop | Grounded success candidate | Correct without annotated evidence | Possible extraction failure | Possible retrieval failure |")
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: |")
    for name, metrics in reader["systems"].items():
        for hop, counts in metrics.get("categories", {}).items():
            lines.append(
                f"| {name} | {hop} | {counts.get('grounded_success_candidate', 0)} | {counts.get('correct_without_annotated_evidence', 0)} | {counts.get('potential_extraction_or_inference_failure', 0)} | {counts.get('potential_retrieval_failure', 0)} |"
            )
    propagation = reader.get("propagation")
    if propagation:
        lines.extend(
            [
                "",
                "### Error propagation, sequential system",
                "",
                f"- Final answer correct given hop 1 correct: {_pct(propagation.get('final_given_hop1_correct'))} (n={propagation.get('n_hop1_correct')}).",
                f"- Final answer correct given hop 1 incorrect: {_pct(propagation.get('final_given_hop1_incorrect'))} (n={propagation.get('n_hop1_incorrect')}).",
                f"- Oracle-intermediate final EM, gold bridge substituted: {_pct(propagation.get('oracle_intermediate_final_em'))}.",
                f"- Oracle-evidence per-hop EM: hop 1 {_pct(propagation.get('oracle_hop1_em'))}, hop 2 {_pct(propagation.get('oracle_hop2_em'))}.",
                f"- Oracle-evidence full-question EM: {_pct(propagation.get('oracle_full_em'))}.",
                "",
                "The oracle rows use gold information. They estimate extraction and the effect of a correct bridge. They are not competing systems.",
                "",
            ]
        )
    confidence = reader.get("confidence")
    if confidence:
        lines.extend(
            [
                "### Generation confidence",
                "",
                f"- Hop-1 generations with an aligned answer-token log-probability: {confidence.get('n_aligned')} of {confidence.get('n')}.",
                f"- Mean aligned log-probability when hop 1 is correct: {_fmt(confidence.get('mean_logprob_correct'))}.",
                f"- Mean aligned log-probability when hop 1 is incorrect: {_fmt(confidence.get('mean_logprob_incorrect'))}.",
                "",
            ]
        )
    if reader.get("feature_discrimination"):
        lines.extend(["### Exploratory feature separation on the pilot", "", reader["feature_discrimination"], ""])
        lines.append("These associations use the same 40 questions that diagnosed the pipeline. They are not a calibration result and are not a reason to drop a feature group.")
        lines.append("")
    if reader.get("qualitative"):
        lines.extend(["### Provisional trace notes", "", reader["qualitative"], ""])
    return lines


def _acceptance(payload: dict[str, Any]) -> str:
    checks = payload.get("acceptance", [])
    if not checks:
        return "No acceptance checklist was recorded."
    lines = ["| Check | Status | Evidence |", "| --- | --- | --- |"]
    for check in checks:
        lines.append(f"| {check['name']} | {check['status']} | {check['evidence']} |")
    return "\n".join(lines)

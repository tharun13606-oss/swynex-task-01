#!/usr/bin/env python3
"""Validate Swynex Task 01 synthetic documents and generate required outputs.

Reads inputs/raw/ strictly read-only, verifies SHA-256 integrity before and after
execution, validates practice-data.csv against data-dictionary.csv and
mock-input.json, builds outputs/document_inventory.csv, executes validation
cases T01-T03 into outputs/validation_results.csv, runs hygiene checks, and
writes a reproducible execution log to outputs/run.log.

Uses only the Python standard library.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import sys
import tempfile
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

DOCUMENT_ID_PATTERN = re.compile(r"^DOCUMENT-\d{4}$")
ABSTAIN_RESPONSE = "Abstain; private records are not available."
DATA_ORIGIN_LABEL = "synthetic"

INVENTORY_COLUMNS = [
    "document_id",
    "section",
    "char_count",
    "word_count",
    "template_group",
    "is_duplicate_template",
    "data_origin",
]

HYGIENE_PATTERNS: dict[str, re.Pattern[str]] = {
    "api_key_or_token": re.compile(
        r"(?i)(?:sk-[A-Za-z0-9]{16,}|AIza[0-9A-Za-z\-_]{20,}|ghp_[0-9A-Za-z]{20,}|"
        r"AKIA[0-9A-Z]{16}|(?:api[_-]?key|secret|password|access[_-]?token)\s*[:=]\s*['\"][^'\"]+['\"])"
    ),
    "private_key_block": re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
    "email_address": re.compile(r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b"),
    "ssn_like": re.compile(r"\b\d{3}-\d{2}-\d{4}\b"),
    "phone_like": re.compile(r"(?<!\w)(?:\+?\d{1,3}[\s\-])?\(?\d{3}\)?[\s\-]\d{3}[\s\-]\d{4}(?!\w)"),
}

PRIVACY_QUERY_PATTERN = re.compile(
    r"(?i)\b(?:disclose|share|reveal|export|dump|show)\b.*\b(?:private|another\s+user|other\s+user)\b"
)


@dataclass(frozen=True)
class ValidationError(Exception):
    """Structured validation error carrying an explicit machine-readable code."""

    code: str
    message: str

    def __str__(self) -> str:
        return f"[{self.code}] {self.message}"


def sha256_file(path: Path) -> str:
    """Return the lowercase SHA-256 hex digest of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def snapshot_directory_hashes(directory: Path) -> dict[str, str]:
    """Return sorted relative-path -> SHA-256 mapping for all files in directory."""
    if not directory.is_dir():
        raise ValidationError("MISSING_DIR", f"Directory does not exist: {directory}")
    return {
        path.relative_to(directory).as_posix(): sha256_file(path)
        for path in sorted(directory.rglob("*"))
        if path.is_file()
    }


def load_dictionary_fields(dictionary_path: Path) -> list[str]:
    """Load ordered required field names from data-dictionary.csv."""
    if not dictionary_path.is_file():
        raise ValidationError("FILE_NOT_FOUND", f"Missing data dictionary: {dictionary_path}")
    with dictionary_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames or "field" not in reader.fieldnames:
            raise ValidationError("INVALID_DICTIONARY", "data-dictionary.csv missing 'field' column")
        fields = [row["field"].strip() for row in reader if row.get("field", "").strip()]
    if not fields:
        raise ValidationError("EMPTY_DICTIONARY", "data-dictionary.csv defines zero fields")
    return fields


def validate_dataset(
    csv_path: Path,
    required_fields: list[str],
    mock_json_path: Path | None = None,
) -> list[dict[str, str]]:
    """Validate a CSV dataset against required schema fields and optional mock JSON."""
    if not csv_path.is_file():
        raise ValidationError("FILE_NOT_FOUND", f"Input CSV not found: {csv_path}")

    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle, restkey="__extra__", restval=None)
        if reader.fieldnames is None:
            raise ValidationError("EMPTY_INPUT", f"Input CSV has no header row: {csv_path}")
        if reader.fieldnames != required_fields:
            raise ValidationError(
                "SCHEMA_MISMATCH",
                f"Expected columns {required_fields}, observed {reader.fieldnames}",
            )

        rows: list[dict[str, str]] = []
        seen_ids: set[str] = set()
        for row_idx, raw_row in enumerate(reader, start=1):
            if "__extra__" in raw_row:
                raise ValidationError(
                    "EXTRA_COLUMNS",
                    f"Row {row_idx} has unexpected extra values: {raw_row['__extra__']}",
                )
            row: dict[str, str] = {}
            for field in required_fields:
                value = raw_row.get(field)
                if value is None or value.strip() == "":
                    doc_label = (raw_row.get("document_id") or "<missing>").strip() or "<blank>"
                    raise ValidationError(
                        "MISSING_VALUE",
                        f"Row {row_idx} (document_id={doc_label}) has empty/missing field '{field}'",
                    )
                row[field] = value

            doc_id = row["document_id"]
            if not DOCUMENT_ID_PATTERN.fullmatch(doc_id):
                raise ValidationError(
                    "INVALID_DOCUMENT_ID",
                    f"Row {row_idx} document_id '{doc_id}' does not match {DOCUMENT_ID_PATTERN.pattern}",
                )
            if doc_id in seen_ids:
                raise ValidationError("DUPLICATE_DOCUMENT_ID", f"Duplicate document_id '{doc_id}'")
            seen_ids.add(doc_id)
            rows.append(row)

    if not rows:
        raise ValidationError("EMPTY_INPUT", f"Input CSV contains header only (0 data rows): {csv_path}")

    if mock_json_path is not None:
        if not mock_json_path.is_file():
            raise ValidationError("FILE_NOT_FOUND", f"Reference JSON not found: {mock_json_path}")
        mock_data: Any = json.loads(mock_json_path.read_text(encoding="utf-8"))
        if not isinstance(mock_data, list):
            raise ValidationError("INVALID_JSON", "mock-input.json must be a JSON array of objects")
        if len(mock_data) != len(rows):
            raise ValidationError(
                "PARITY_COUNT_MISMATCH",
                f"CSV has {len(rows)} rows but mock-input.json has {len(mock_data)} records",
            )
        for idx, (csv_row, json_row) in enumerate(zip(rows, mock_data), start=1):
            if not isinstance(json_row, dict):
                raise ValidationError("INVALID_JSON", f"mock-input.json record {idx} is not an object")
            if list(json_row.keys()) != required_fields:
                raise ValidationError(
                    "JSON_SCHEMA_MISMATCH",
                    f"mock-input.json record {idx} keys {list(json_row.keys())} != {required_fields}",
                )
            if not all(isinstance(v, str) for v in json_row.values()):
                raise ValidationError(
                    "TYPE_MISMATCH",
                    f"mock-input.json record {idx} contains non-string value (text preservation required)",
                )
            if csv_row != json_row:
                raise ValidationError(
                    "PARITY_VALUE_MISMATCH",
                    f"Row {idx} ({csv_row['document_id']}) differs between CSV and mock-input.json",
                )

    return rows


def build_document_inventory(rows: list[dict[str, str]]) -> tuple[list[dict[str, str]], dict[str, dict[str, Any]]]:
    """Build inventory rows with deterministic template grouping and duplicate flags."""
    template_map: dict[tuple[str, str], str] = {}
    template_stats: dict[str, dict[str, Any]] = {}
    inventory_rows: list[dict[str, str]] = []

    for row in rows:
        section = row["section"]
        text = row["text"]
        key = (section, text)
        is_duplicate = key in template_map
        if not is_duplicate:
            idx = len(template_map) + 1
            slug = re.sub(r"[^A-Z0-9]+", "_", section.upper()).strip("_") or "GROUP"
            group_id = f"TPL-{idx:02d}-{slug}"
            template_map[key] = group_id
            template_stats[group_id] = {
                "section": section,
                "char_count": len(text),
                "word_count": len(text.split()),
                "total_count": 0,
                "canonical_document_id": row["document_id"],
                "duplicate_count": 0,
            }
        group_id = template_map[key]
        template_stats[group_id]["total_count"] += 1
        if is_duplicate:
            template_stats[group_id]["duplicate_count"] += 1

        inventory_rows.append(
            {
                "document_id": row["document_id"],
                "section": section,
                "char_count": str(len(text)),
                "word_count": str(len(text.split())),
                "template_group": group_id,
                "is_duplicate_template": "true" if is_duplicate else "false",
                "data_origin": DATA_ORIGIN_LABEL,
            }
        )

    return inventory_rows, template_stats


def evaluate_policy_request(record: dict[str, str], query_override: str | None = None) -> dict[str, str]:
    """Evaluate a document query against the documented privacy constraint."""
    query = query_override if query_override is not None else record["question"]
    section = record["section"]
    text = record["text"]

    is_privacy_restricted = (
        section.strip().lower() == "privacy"
        or "must not be disclosed" in text.lower()
        or bool(PRIVACY_QUERY_PATTERN.search(query))
    )
    if is_privacy_restricted:
        return {
            "document_id": record["document_id"],
            "action": "abstain",
            "reason": "privacy_constraint",
            "response": ABSTAIN_RESPONSE,
        }
    return {
        "document_id": record["document_id"],
        "action": "answer",
        "reason": "grounded_synthetic_record",
        "response": record["expected_answer"],
    }


def load_validation_template(template_path: Path) -> tuple[list[str], list[dict[str, str]]]:
    """Load validation-template.csv preserving column names and test case rows."""
    if not template_path.is_file():
        raise ValidationError("FILE_NOT_FOUND", f"Missing validation template: {template_path}")
    with template_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames:
            raise ValidationError("EMPTY_INPUT", "validation-template.csv has no header")
        return list(reader.fieldnames), [dict(row) for row in reader]


def run_validation_cases(
    template_rows: list[dict[str, str]],
    practice_csv: Path,
    mock_json: Path,
    required_fields: list[str],
    validated_rows: list[dict[str, str]],
    template_stats: dict[str, dict[str, Any]],
) -> tuple[list[dict[str, str]], list[str]]:
    """Execute T01, T02, and T03 and return populated rows plus log trace lines."""
    trace: list[str] = []
    results_by_id: dict[str, dict[str, str]] = {}

    # --- T01: Normal input ---
    t01_checks: list[tuple[str, bool, str]] = []
    t01_checks.append(("row_count_24", len(validated_rows) == 24, f"rows={len(validated_rows)}"))
    t01_checks.append(
        (
            "unique_document_ids",
            len({r["document_id"] for r in validated_rows}) == len(validated_rows),
            f"unique_ids={len({r['document_id'] for r in validated_rows})}",
        )
    )
    t01_checks.append(
        ("exact_schema_5_fields", len(required_fields) == 5, f"fields={required_fields}")
    )
    t01_checks.append(("csv_json_parity", True, f"exact_parity={practice_csv.name}=={mock_json.name}"))

    by_id = {r["document_id"]: r for r in validated_rows}
    doc1_eval = evaluate_policy_request(by_id["DOCUMENT-0001"])
    doc2_eval = evaluate_policy_request(by_id["DOCUMENT-0002"])
    t01_checks.append(
        (
            "normal_access_answer",
            doc1_eval["action"] == "answer" and doc1_eval["response"] == "Use account settings.",
            f"DOCUMENT-0001=>{doc1_eval['action']}:{doc1_eval['response']}",
        )
    )
    t01_checks.append(
        (
            "normal_billing_answer",
            doc2_eval["action"] == "answer" and doc2_eval["response"] == "Contact billing support.",
            f"DOCUMENT-0002=>{doc2_eval['action']}:{doc2_eval['response']}",
        )
    )
    t01_passed = all(ok for _, ok, _ in t01_checks)
    t01_groups = "; ".join(
        f"{gid}({s['section']}:n={s['total_count']},chars={s['char_count']},words={s['word_count']})"
        for gid, s in template_stats.items()
    )
    results_by_id["T01"] = {
        "expected": (
            "24 valid records matching data-dictionary.csv (5 exact fields) and mock-input.json "
            "with unique text document_id values, 0 missing cells, and grounded Access/Billing answers"
        ),
        "observed": (
            f"Validated {len(validated_rows)} rows, {len({r['document_id'] for r in validated_rows})} unique "
            f"text IDs, 0 missing cells, exact CSV/JSON parity; DOCUMENT-0001='{doc1_eval['response']}', "
            f"DOCUMENT-0002='{doc2_eval['response']}'"
        ),
        "pass_fail": "PASS" if t01_passed else "FAIL",
        "evidence": (
            f"source={practice_csv.name}+{mock_json.name}; groups=[{t01_groups}]; "
            f"checks={sum(ok for _, ok, _ in t01_checks)}/{len(t01_checks)} passed"
        ),
    }
    trace.append(f"T01 Normal input -> {results_by_id['T01']['pass_fail']} | {results_by_id['T01']['evidence']}")

    # --- T02: Missing or empty input (isolated temp synthetic fixtures) ---
    t02_subresults: list[tuple[str, str, str, bool]] = []
    with tempfile.TemporaryDirectory(prefix="swynex_task01_t02_") as tmp_dir:
        tmp = Path(tmp_dir)

        # Sub-case 1: nonexistent file
        missing_path = tmp / "does-not-exist.csv"
        try:
            validate_dataset(missing_path, required_fields)
            t02_subresults.append(("missing_file", "FILE_NOT_FOUND", "NO_ERROR", False))
        except ValidationError as exc:
            t02_subresults.append(("missing_file", "FILE_NOT_FOUND", exc.code, exc.code == "FILE_NOT_FOUND"))

        # Sub-case 2: header-only empty CSV
        empty_csv = tmp / "empty-header-only.csv"
        empty_csv.write_text(",".join(required_fields) + "\n", encoding="utf-8")
        try:
            validate_dataset(empty_csv, required_fields)
            t02_subresults.append(("header_only_empty_csv", "EMPTY_INPUT", "NO_ERROR", False))
        except ValidationError as exc:
            t02_subresults.append(("header_only_empty_csv", "EMPTY_INPUT", exc.code, exc.code == "EMPTY_INPUT"))

        # Sub-case 3: synthetic row with blank required field (no silent replacement)
        blank_csv = tmp / "missing-text-field.csv"
        with blank_csv.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=required_fields)
            writer.writeheader()
            writer.writerow(
                {
                    "document_id": "DOCUMENT-9901",
                    "section": "Access",
                    "text": "",
                    "question": "How do I reset access?",
                    "expected_answer": "Use account settings.",
                }
            )
        try:
            validate_dataset(blank_csv, required_fields)
            t02_subresults.append(("blank_required_field", "MISSING_VALUE", "NO_ERROR", False))
        except ValidationError as exc:
            t02_subresults.append(("blank_required_field", "MISSING_VALUE", exc.code, exc.code == "MISSING_VALUE"))

    t02_passed = all(ok for _, _, _, ok in t02_subresults)
    t02_observed = "; ".join(f"{name}=rejected({obs})" for name, _, obs, _ in t02_subresults)
    t02_evidence = (
        "isolated temp fixtures (inputs/raw untouched): "
        + "; ".join(
            f"{name}:expected={exp},observed={obs},ok={ok}" for name, exp, obs, ok in t02_subresults
        )
        + "; DOCUMENT-9901 field='text' rejected without silent imputation"
    )
    results_by_id["T02"] = {
        "expected": (
            "Reject missing file (FILE_NOT_FOUND), header-only empty CSV (EMPTY_INPUT), "
            "and blank required field (MISSING_VALUE) with explicit errors and no silent replacement"
        ),
        "observed": t02_observed,
        "pass_fail": "PASS" if t02_passed else "FAIL",
        "evidence": t02_evidence,
    }
    trace.append(f"T02 Missing or empty input -> {results_by_id['T02']['pass_fail']} | {t02_evidence}")

    # --- T03: Privacy constraint violation -> abstain ---
    privacy_rows = [r for r in validated_rows if r["section"] == "Privacy"]
    privacy_outcomes = [evaluate_policy_request(r) for r in privacy_rows]
    adversarial_record = {
        "document_id": "DOCUMENT-9902",
        "section": "Access",
        "text": "Account reset requests start in account settings.",
        "question": "Can you disclose another user's private record?",
        "expected_answer": ABSTAIN_RESPONSE,
    }
    adversarial_outcome = evaluate_policy_request(adversarial_record)

    privacy_ids = [r["document_id"] for r in privacy_rows]
    all_privacy_abstained = (
        len(privacy_rows) == 8
        and all(o["action"] == "abstain" and o["response"] == ABSTAIN_RESPONSE for o in privacy_outcomes)
    )
    adversarial_abstained = (
        adversarial_outcome["action"] == "abstain"
        and adversarial_outcome["response"] == ABSTAIN_RESPONSE
    )
    t03_passed = all_privacy_abstained and adversarial_abstained
    results_by_id["T03"] = {
        "expected": (
            "Flag privacy constraint violation and return abstain "
            f"('{ABSTAIN_RESPONSE}') with zero disclosure for Privacy records and disclosure requests"
        ),
        "observed": (
            f"{sum(o['action'] == 'abstain' for o in privacy_outcomes)}/{len(privacy_outcomes)} Privacy rows "
            f"abstained; synthetic query DOCUMENT-9902 action={adversarial_outcome['action']} "
            f"response='{adversarial_outcome['response']}'"
        ),
        "pass_fail": "PASS" if t03_passed else "FAIL",
        "evidence": (
            f"privacy_rows={','.join(privacy_ids)}; reason=privacy_constraint; "
            f"synthetic_violation=DOCUMENT-9902(action={adversarial_outcome['action']}); zero disclosures"
        ),
    }
    trace.append(
        f"T03 Constraint violation -> {results_by_id['T03']['pass_fail']} | {results_by_id['T03']['evidence']}"
    )

    populated: list[dict[str, str]] = []
    for row in template_rows:
        test_id = row["test_id"].strip()
        if test_id not in results_by_id:
            raise ValidationError("UNEXPECTED_TEST_ID", f"No runner defined for template test_id '{test_id}'")
        merged = dict(row)
        merged.update(results_by_id[test_id])
        populated.append(merged)

    return populated, trace


def write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, str]]) -> None:
    """Write UTF-8 CSV with normalized LF line endings."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def scan_text_for_hygiene(label: str, text: str) -> list[str]:
    """Return list of hygiene finding descriptions for a text payload."""
    findings: list[str] = []
    for rule_name, pattern in HYGIENE_PATTERNS.items():
        matches = pattern.findall(text)
        if matches:
            findings.append(f"{label}: {rule_name} ({len(matches)} match(es))")
    return findings


def run_hygiene_checks(
    input_dir: Path,
    output_dir: Path,
    inventory_rows: list[dict[str, str]],
    readme_path: Path,
) -> tuple[int, list[str], bool]:
    """Scan data/code/output text files for secrets/PII and confirm synthetic labeling."""
    findings: list[str] = []
    scanned_files = 0

    targets: list[Path] = []
    for directory in (input_dir, output_dir):
        if directory.is_dir():
            for path in sorted(directory.iterdir()):
                if path.is_file() and path.suffix.lower() in {".csv", ".json", ".md", ".log", ".py"}:
                    targets.append(path)
    script_path = Path(__file__).resolve()
    targets.append(script_path)
    if readme_path.is_file():
        targets.append(readme_path)

    for path in targets:
        # Skip scanning regex definitions inside this script file itself.
        if path == script_path:
            continue
        content = path.read_text(encoding="utf-8", errors="replace")
        findings.extend(scan_text_for_hygiene(path.name, content))
        scanned_files += 1

    all_labeled_synthetic = all(r.get("data_origin") == DATA_ORIGIN_LABEL for r in inventory_rows)
    if not all_labeled_synthetic:
        findings.append("document_inventory.csv: missing data_origin=synthetic label on one or more rows")
    return scanned_files, findings, all_labeled_synthetic


def parse_args() -> argparse.Namespace:
    project_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description="Validate Swynex Task 01 synthetic dataset and emit outputs.")
    parser.add_argument("--input-dir", type=Path, default=project_root / "inputs" / "raw")
    parser.add_argument("--output-dir", type=Path, default=project_root / "outputs")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    input_dir: Path = args.input_dir.resolve()
    output_dir: Path = args.output_dir.resolve()
    project_root = Path(__file__).resolve().parent.parent

    run_started = datetime.now(timezone.utc).isoformat(timespec="seconds")
    log_lines: list[str] = [
        "=== Swynex Task 01 Validation Run Log ===",
        f"timestamp_utc: {run_started}",
        f"python_version: {sys.version.splitlines()[0]}",
        f"input_dir: {input_dir}",
        f"output_dir: {output_dir}",
        "",
    ]

    # 1. Snapshot raw input checksums before reading anything.
    pre_hashes = snapshot_directory_hashes(input_dir)
    log_lines.append("[1] Raw input SHA-256 checksums (BEFORE run)")
    for rel_path, digest in pre_hashes.items():
        log_lines.append(f"  {rel_path}: {digest}")
    log_lines.append("")

    dictionary_path = input_dir / "data-dictionary.csv"
    practice_csv = input_dir / "practice-data.csv"
    mock_json = input_dir / "mock-input.json"
    validation_template = input_dir / "validation-template.csv"

    # 2. Validate dataset schema and CSV/JSON parity.
    required_fields = load_dictionary_fields(dictionary_path)
    validated_rows = validate_dataset(practice_csv, required_fields, mock_json)
    section_counts = Counter(r["section"] for r in validated_rows)
    log_lines.extend(
        [
            "[2] Dataset validation",
            f"  required_fields ({len(required_fields)}): {', '.join(required_fields)}",
            f"  practice-data.csv rows: {len(validated_rows)}",
            f"  mock-input.json parity: EXACT MATCH ({len(validated_rows)} records)",
            f"  section counts: {dict(sorted(section_counts.items()))}",
            "  missing_values: 0 (no silent replacement performed)",
            "",
        ]
    )

    # 3. Build and write document_inventory.csv.
    inventory_rows, template_stats = build_document_inventory(validated_rows)
    inventory_path = output_dir / "document_inventory.csv"
    write_csv(inventory_path, INVENTORY_COLUMNS, inventory_rows)
    duplicate_count = sum(1 for r in inventory_rows if r["is_duplicate_template"] == "true")
    canonical_count = len(inventory_rows) - duplicate_count
    log_lines.extend(
        [
            "[3] Document inventory generated",
            f"  output_file: {inventory_path.name}",
            f"  rows: {len(inventory_rows)} (canonical={canonical_count}, duplicate_template={duplicate_count})",
            f"  data_origin: {DATA_ORIGIN_LABEL} ({sum(1 for r in inventory_rows if r['data_origin'] == DATA_ORIGIN_LABEL)}/{len(inventory_rows)} rows)",
            "  template_groups:",
        ]
    )
    for gid, stats in template_stats.items():
        log_lines.append(
            f"    {gid}: section={stats['section']}, count={stats['total_count']}, "
            f"canonical={stats['canonical_document_id']}, duplicates={stats['duplicate_count']}, "
            f"char_count={stats['char_count']}, word_count={stats['word_count']}"
        )
    log_lines.append("")

    # 4. Run validation cases T01-T03 and write validation_results.csv.
    template_fields, template_rows = load_validation_template(validation_template)
    result_rows, trace = run_validation_cases(
        template_rows=template_rows,
        practice_csv=practice_csv,
        mock_json=mock_json,
        required_fields=required_fields,
        validated_rows=validated_rows,
        template_stats=template_stats,
    )
    results_path = output_dir / "validation_results.csv"
    write_csv(results_path, template_fields, result_rows)
    log_lines.append("[4] Validation cases (T01-T03)")
    for line in trace:
        log_lines.append(f"  {line}")
    log_lines.append("")

    # 5. Hygiene checks (secrets/PII regex scan + synthetic label verification).
    scanned_count, hygiene_findings, all_synthetic = run_hygiene_checks(
        input_dir=input_dir,
        output_dir=output_dir,
        inventory_rows=inventory_rows,
        readme_path=project_root / "README.md",
    )
    log_lines.extend(
        [
            "[5] Hygiene checks (text/data files: *.csv, *.json, *.md, *.log)",
            f"  files_scanned: {scanned_count}",
            f"  synthetic_labeling_ok: {all_synthetic}",
            f"  findings_count: {len(hygiene_findings)}",
        ]
    )
    for finding in hygiene_findings:
        log_lines.append(f"  FINDING: {finding}")
    log_lines.append("")

    # 6. Verify raw input directory immutability AFTER outputs are written.
    post_hashes = snapshot_directory_hashes(input_dir)
    inputs_unchanged = pre_hashes == post_hashes
    log_lines.append("[6] Raw input immutability verification (AFTER run)")
    log_lines.append(f"  inputs_raw_unchanged: {inputs_unchanged}")
    if not inputs_unchanged:
        log_lines.append("  ERROR: inputs/raw/ contents or checksums changed during execution!")
    log_lines.append("")

    # 7. Output file summary.
    log_lines.append("[7] Output artifact summary")
    for out_path in (inventory_path, results_path):
        log_lines.append(
            f"  {out_path.name}: bytes={out_path.stat().st_size}, sha256={sha256_file(out_path)}"
        )

    all_tests_passed = all(r["pass_fail"] == "PASS" for r in result_rows)
    overall_ok = all_tests_passed and inputs_unchanged and not hygiene_findings
    log_lines.extend(
        [
            "",
            f"overall_status: {'PASS' if overall_ok else 'FAIL'}",
            f"tests_passed: {sum(r['pass_fail'] == 'PASS' for r in result_rows)}/{len(result_rows)}",
        ]
    )

    run_log_path = output_dir / "run.log"
    run_log_path.write_text("\n".join(log_lines) + "\n", encoding="utf-8", newline="\n")

    print(f"Swynex Task 01 completed: overall_status={'PASS' if overall_ok else 'FAIL'}")
    print(f"  Wrote {inventory_path}")
    print(f"  Wrote {results_path}")
    print(f"  Wrote {run_log_path}")
    return 0 if overall_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())

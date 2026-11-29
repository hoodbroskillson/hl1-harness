"""Phase 12 Workstream 2 tests: CI FLINT/Arb workflow wiring & smooth-moduli soundness hardening."""

from __future__ import annotations

import re
from fractions import Fraction
from pathlib import Path

import pytest

from hl1_harness.radial_smooth_certifier import (
    SMOOTH_MODULI_REGIMES,
    SmoothModuliRegime,
    certify_radial_tilted_iv,
    certify_stadlmann_h2_record,
    effective_smooth_threshold,
    get_smooth_moduli_regime,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
WORKFLOW_PATH = REPO_ROOT / ".github" / "workflows" / "verify.yml"


def _parse_github_workflow_yaml(text: str) -> dict[str, dict[str, object]]:
    """Validate basic YAML well-formedness and extract top-level jobs/steps.

    Uses PyYAML (`yaml.safe_load`) when installed, and also performs a strict
    zero-dependency structural check (no tabs, consistent indentation, valid keys)
    so the test runs reliably in minimal environments.
    """
    try:
        import yaml  # type: ignore[import-untyped]
    except ModuleNotFoundError:
        yaml = None

    if yaml is not None:
        loaded = yaml.safe_load(text)
        assert isinstance(loaded, dict), "Workflow YAML root must be a mapping."
        assert "jobs" in loaded and isinstance(loaded["jobs"], dict)
        return loaded["jobs"]

    lines = text.splitlines()
    assert lines, "Workflow YAML must not be empty."

    # Validate no tab indentation and extract job blocks + their step run commands.
    jobs: dict[str, dict[str, object]] = {}
    in_jobs = False
    current_job: str | None = None
    in_block_scalar = False
    block_indent = -1

    for lineno, raw in enumerate(lines, start=1):
        stripped = raw.strip()
        if not stripped or stripped.startswith("#"):
            continue
        indent = len(raw) - len(raw.lstrip(" "))
        assert "\t" not in raw[: indent + 1], f"Tab indentation on line {lineno}."

        if in_block_scalar:
            if indent > block_indent:
                if current_job is not None:
                    jobs[current_job]["raw_lines"].append(raw)  # type: ignore[union-attr]
                continue
            in_block_scalar = False
            block_indent = -1

        if indent == 0:
            assert ":" in stripped, f"Invalid top-level YAML entry on line {lineno}: {raw}"
            key = stripped.split(":", 1)[0].strip()
            in_jobs = key == "jobs"
            current_job = None
            continue

        if in_jobs and indent == 2 and stripped.endswith(":"):
            job_id = stripped[:-1].strip()
            assert re.fullmatch(r"[A-Za-z0-9_-]+", job_id), f"Invalid job id: {job_id}"
            current_job = job_id
            jobs[current_job] = {"name": "", "runs-on": "", "raw_lines": []}
            continue

        if in_jobs and current_job is not None:
            jobs[current_job]["raw_lines"].append(raw)  # type: ignore[union-attr]
            if indent == 4 and stripped.startswith("name:"):
                jobs[current_job]["name"] = stripped.split(":", 1)[1].strip()
            elif indent == 4 and stripped.startswith("runs-on:"):
                jobs[current_job]["runs-on"] = stripped.split(":", 1)[1].strip()
            if stripped.endswith("|") or stripped.endswith(">"):
                in_block_scalar = True
                block_indent = indent

    assert jobs, "No jobs parsed from workflow YAML."
    return jobs


def test_verify_workflow_yaml_includes_flint_arb_job() -> None:
    """Verify .github/workflows/verify.yml is valid YAML and runs FLINT/Arb verification."""
    assert WORKFLOW_PATH.is_file(), f"Missing workflow file: {WORKFLOW_PATH}"
    text = WORKFLOW_PATH.read_text(encoding="utf-8")
    jobs = _parse_github_workflow_yaml(text)

    assert "python-verify" in jobs
    assert "lean4-verify" in jobs
    assert "flint-arb-verify" in jobs

    flint_job = jobs["flint-arb-verify"]
    assert flint_job.get("name") == "FLINT/Arb H_2 <= 30,634 Verification"
    assert flint_job.get("runs-on") == "ubuntu-latest"

    if "steps" in flint_job:
        steps = flint_job["steps"]
        assert isinstance(steps, list)
        run_cmds = [str(step.get("run", "")) for step in steps if isinstance(step, dict)]
        uses_list = [str(step.get("uses", "")) for step in steps if isinstance(step, dict)]
        combined = "\n".join(run_cmds)
        assert any("astral-sh/setup-uv" in u for u in uses_list)
    else:
        combined = "\n".join(flint_job["raw_lines"])  # type: ignore[arg-type]
        assert "astral-sh/setup-uv" in combined

    assert (
        "uv run --no-project --with python-flint==0.8.0 python results/classical-bv-30634/selftest.py"
        in combined
    )
    assert (
        "uv run --no-project --with python-flint==0.8.0 python results/classical-bv-30634/certificate.py"
        in combined
    )
    assert (
        "uv run --no-project --with python-flint==0.8.0 python results/classical-bv-30634/barrier.py"
        in combined
    )


def test_smooth_moduli_regime_soundness_metadata() -> None:
    """Verify requires_smooth_sieve_support, soundness_classification, and smooth_support_caveat."""
    bv = get_smooth_moduli_regime("BV")
    assert bv.requires_smooth_sieve_support is False
    assert bv.soundness_classification == "unconditional_classical_BV"
    assert bv.smooth_support_caveat is None
    bv_dict = bv.to_dict(m=3)
    assert bv_dict["requires_smooth_sieve_support"] is False
    assert bv_dict["soundness_classification"] == "unconditional_classical_BV"
    assert bv_dict["smooth_support_caveat"] is None

    eh = get_smooth_moduli_regime("EH")
    assert eh.requires_smooth_sieve_support is False
    assert eh.soundness_classification == "conditional_EH"
    assert eh.smooth_support_caveat is None

    for name in ("Zhang_2014", "Polymath8a_2014", "Stadlmann_2023"):
        reg = get_smooth_moduli_regime(name)
        assert reg.requires_smooth_sieve_support is True
        assert reg.soundness_classification == "unconditional_requires_smooth_support_sieve"
        assert reg.smooth_support_caveat is not None
        assert "smooth" in reg.smooth_support_caveat.lower()
        assert name in reg.smooth_support_caveat
        d = reg.to_dict(m=3)
        assert d["requires_smooth_sieve_support"] is True
        assert d["soundness_classification"] == "unconditional_requires_smooth_support_sieve"
        assert d["smooth_support_caveat"] == reg.smooth_support_caveat

    # Custom conditional unrestricted level-of-distribution regime
    custom_cond = SmoothModuliRegime(
        name="Hypothetical_Unrestricted_055",
        theta=Fraction(11, 20),
        unconditional=False,
        citation="Conjectural",
        notes="Hypothetical unrestricted theta = 0.55.",
        requires_smooth_sieve_support=False,
    )
    assert custom_cond.soundness_classification == "conditional_unrestricted_level_of_distribution"
    assert custom_cond.smooth_support_caveat is None

    # Registry keys remain backward-compatible
    assert set(SMOOTH_MODULI_REGIMES.keys()) == {
        "BV",
        "Zhang_2014",
        "Polymath8a_2014",
        "Stadlmann_2023",
        "EH",
    }


def test_effective_smooth_threshold_behavior() -> None:
    """Verify effective_smooth_threshold applies zero loss to BV and scales smooth regimes."""
    # Classical BV has zero smooth-support caveat regardless of smooth_loss_factor
    assert effective_smooth_threshold("BV", m=3, smooth_loss_factor=Fraction(1, 1)) == Fraction(8, 1)
    assert effective_smooth_threshold("BV", m=3, smooth_loss_factor="0.90") == Fraction(8, 1)
    assert effective_smooth_threshold("EH", m=3, smooth_loss_factor="0.90") == Fraction(4, 1)

    # Stadlmann_2023: base 160/21; at smooth_loss_factor = 20/21, threshold equals BV's 8
    assert effective_smooth_threshold("Stadlmann_2023", m=3) == Fraction(160, 21)
    assert effective_smooth_threshold(
        "Stadlmann_2023", m=3, smooth_loss_factor=Fraction(20, 21)
    ) == Fraction(8, 1)
    assert effective_smooth_threshold(
        "Stadlmann_2023", m=3, smooth_loss_factor="0.95"
    ) == Fraction(3200, 399)
    assert effective_smooth_threshold(
        get_smooth_moduli_regime("Polymath8a_2014"), m=3, smooth_loss_factor=Fraction(9, 10)
    ) == Fraction(4000, 471)

    with pytest.raises(ValueError):
        effective_smooth_threshold("Stadlmann_2023", m=3, smooth_loss_factor=0)
    with pytest.raises(ValueError):
        effective_smooth_threshold("Stadlmann_2023", m=3, smooth_loss_factor="1.05")


def test_unrestricted_certification_caveat_stadlmann_vs_bv() -> None:
    """Certifying an unrestricted functional under Stadlmann_2023 must emit the smooth-support caveat,
    while classical BV has smooth_support_caveat is None.
    """
    common_kwargs = dict(
        k=1000,
        A="9000",
        B="18.5",
        beta="0.97",
        T="0.12",
        layer_u=["0.01", "0.04", "0.08", "0.12"],
        layer_theta=["12", "20", "30", "45"],
        rho=0,
        m=3,
        eta_denom="0",
        n_lin=64,
        n_log=16,
        dps=35,
    )

    bv_cert = certify_radial_tilted_iv(regime="BV", **common_kwargs)
    assert bv_cert.soundness_classification == "unconditional_classical_BV"
    assert bv_cert.smooth_support_caveat is None
    assert bv_cert.to_dict()["smooth_support_caveat"] is None
    assert not any("SOUNDNESS CAVEAT" in d for d in bv_cert.diagnostics)

    stad_cert = certify_radial_tilted_iv(regime="Stadlmann_2023", **common_kwargs)
    assert stad_cert.soundness_classification == "unconditional_requires_smooth_support_sieve"
    assert stad_cert.smooth_support_caveat is not None
    assert "unrestricted" in stad_cert.smooth_support_caveat.lower()
    assert "smooth" in stad_cert.smooth_support_caveat.lower()
    assert stad_cert.to_dict()["soundness_classification"] == (
        "unconditional_requires_smooth_support_sieve"
    )
    assert stad_cert.to_dict()["smooth_support_caveat"] == stad_cert.smooth_support_caveat
    assert any("SOUNDNESS CAVEAT" in d for d in stad_cert.diagnostics)

    eh_cert = certify_radial_tilted_iv(regime="EH", **common_kwargs)
    assert eh_cert.soundness_classification == "conditional_EH"
    assert eh_cert.smooth_support_caveat is None


def test_stadlmann_report_carries_smooth_support_caveat() -> None:
    """RadialSmoothReport for Stadlmann_2023 must surface the smooth-support caveat and never
    claim unconditional full-moduli validity in its Markdown output.
    """
    report = certify_stadlmann_h2_record(
        n_layers=96,
        n_lin=128,
        n_log=24,
        dps=35,
    )
    assert report.soundness_classification == "unconditional_requires_smooth_support_sieve"
    assert report.smooth_support_caveat is not None
    assert report.cert_result.soundness_classification == (
        "unconditional_requires_smooth_support_sieve"
    )
    assert report.cert_result.smooth_support_caveat is not None

    by_reg = {row["regime"]: row for row in report.regime_comparisons}
    assert by_reg["BV"]["requires_smooth_sieve_support"] is False
    assert by_reg["BV"]["smooth_support_caveat"] is None
    assert by_reg["Stadlmann_2023"]["requires_smooth_sieve_support"] is True
    assert by_reg["Stadlmann_2023"]["smooth_support_caveat"] is not None

    md = report.render_markdown()
    assert "Soundness Caveat" in md
    assert "unconditional_requires_smooth_support_sieve" in md
    assert "Certified Unconditional $H_2$ Bound" not in md

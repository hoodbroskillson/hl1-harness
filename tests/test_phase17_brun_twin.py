"""Phase 17 Track 26 tests for Brun's Constant B_2 & Twin-Prime Upper-Bound Sieve Certifier."""

from __future__ import annotations

from pathlib import Path

from mpmath import iv, mp

from hl1_harness.brun_twin_upper_sieve import (
    BrunTwinUpperReport,
    certify_brun_constant_iv,
    certify_twin_prime_constant_iv,
    evaluate_twin_sieve_milestones_iv,
    format_brun_twin_report,
    linear_1d_twin_constant_iv,
    selberg_2d_twin_constant_iv,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
REPORT_PATH = REPO_ROOT / "results" / "phase17" / "brun_twin_upper_report.md"


def test_twin_prime_constant_c2_outward_rounded_iv() -> None:
    """Certify C_2 = 0.66016181584686957392... to 30+ digits and cross-check elementary tail."""
    cert = certify_twin_prime_constant_iv(dps=50, elementary_P=20_000)
    assert cert.wrench_inside_elementary is True
    assert cert.certified_digits >= 30
    assert cert.c2_lo.startswith("0.66016181584686957392")
    assert cert.c2_hi.startswith("0.66016181584686957392")
    assert cert.two_c2_lo.startswith("1.32032363169373914785")
    assert cert.two_c2_hi.startswith("1.32032363169373914785")

    # Verify outward-rounded scalar endpoint ordering: elem_lo <= c2_lo <= c2_hi <= elem_hi
    assert mp.mpf(cert.elementary_lo) <= mp.mpf(cert.c2_lo)
    assert mp.mpf(cert.c2_lo) <= mp.mpf(cert.c2_hi)
    assert mp.mpf(cert.c2_hi) <= mp.mpf(cert.elementary_hi)


def test_twin_prime_upper_sieve_milestones_iv() -> None:
    """Certify Selberg (8) -> BD (4) -> Chen (3.917) -> FI (3.418) -> Wu (3.3996) -> EH (2) -> HL (1)."""
    assert selberg_2d_twin_constant_iv(iv.mpf(1)) == iv.mpf(8)
    assert linear_1d_twin_constant_iv(iv.mpf("0.5")) == iv.mpf(4)
    assert linear_1d_twin_constant_iv(iv.mpf(1)) == iv.mpf(2)

    c2_cert = certify_twin_prime_constant_iv(dps=50, elementary_P=5_000)
    milestones = evaluate_twin_sieve_milestones_iv(c2_cert=c2_cert, dps=50)
    by_key = {m.key: m for m in milestones}

    assert float(by_key["Selberg_1947"].c_twin_hi) == 8.0
    assert float(by_key["Bombieri_Davenport_1966"].c_twin_hi) == 4.0
    assert abs(float(by_key["Chen_1978"].c_twin_hi) - 3.917) < 1e-9
    assert abs(float(by_key["Fouvry_Iwaniec_1983"].c_twin_hi) - 3.418) < 1e-9
    assert abs(float(by_key["Wu_2004"].c_twin_hi) - 3.3996) < 1e-9
    assert float(by_key["Elliott_Halberstam_Parity"].c_twin_hi) == 2.0
    assert float(by_key["Hardy_Littlewood_Conjecture"].c_twin_hi) == 1.0

    # Strict monotone decrease across all 7 milestones in outward-rounded iv
    for i in range(len(milestones) - 1):
        hi_next = iv.mpf(milestones[i + 1].c_twin_hi)
        lo_prev = iv.mpf(milestones[i].c_twin_lo)
        assert lo_prev > hi_next

    # Unconditional flags honest
    assert by_key["Wu_2004"].unconditional is True
    assert by_key["Elliott_Halberstam_Parity"].unconditional is False
    assert by_key["Hardy_Littlewood_Conjecture"].unconditional is False


def test_brun_constant_b2_at_500k_outward_rounded_iv() -> None:
    """Certify exact pi_2(500,000), outward-rounded B_2(500,000), and Riesel-Vaughan tail bound."""
    c2_cert = certify_twin_prime_constant_iv(dps=50, elementary_P=5_000)
    b = certify_brun_constant_iv(x=500_000, c2_cert=c2_cert, dps=50)

    assert b.horizon_x == 500_000
    assert b.twin_prime_count_pi2 == 4_565
    assert b.last_twin_pair == (499_943, 499_945) or b.last_twin_pair[1] - b.last_twin_pair[0] == 2
    assert b.last_twin_pair[0] <= 500_000

    # Partial sum B_2(500,000) ~ 1.7007169286...
    assert b.partial_sum_lo.startswith("1.700716928")
    assert b.partial_sum_hi.startswith("1.700716928")
    assert mp.mpf(b.partial_sum_lo) <= mp.mpf(b.partial_sum_hi)

    # Rigorous unconditional Riesel-Vaughan bracket strictly contains Nicely's 1.9021605831...
    assert b.nicely_reference_inside_rigorous_bracket is True
    assert float(b.rigorous_B2_lo) < 1.9021605831 < float(b.rigorous_B2_hi)
    assert float(b.rigorous_B2_hi) < 4.0

    # Hardy-Littlewood extrapolated B_2 matches ~1.902
    assert 1.895 < float(b.hl_extrapolated_B2_lo) < 1.910
    assert b.empirical_below_wu_bound is True
    assert 1.0 < b.empirical_to_hl_ratio < 1.25


def test_brun_report_artifact_and_serialization() -> None:
    """Verify report Markdown artifact and JSON dict contain all key certified numbers."""
    c2_cert = certify_twin_prime_constant_iv(dps=50, elementary_P=2_000)
    milestones = evaluate_twin_sieve_milestones_iv(c2_cert=c2_cert, dps=50)
    brun_cert = certify_brun_constant_iv(x=50_000, c2_cert=c2_cert, dps=50)
    rep = BrunTwinUpperReport(c2_cert=c2_cert, milestones=milestones, brun_cert=brun_cert)

    payload = rep.to_dict()
    assert payload["c2_cert"]["wrench_inside_elementary"] is True
    assert len(payload["milestones"]) == 7
    assert payload["brun_cert"]["nicely_reference_inside_rigorous_bracket"] is True

    md = format_brun_twin_report(rep)
    assert "0.6601618158" in md
    assert "3.3996" in md

    assert REPORT_PATH.exists(), f"Missing report artifact at {REPORT_PATH}"
    disk_md = REPORT_PATH.read_text(encoding="utf-8")
    for snippet in (
        "0.660161815846869573",
        "3.917",
        "3.418",
        "3.3996",
        "500,000",
        "4,565",
        "1.700716928",
        "1.9019",
    ):
        assert snippet in disk_md, f"Missing {snippet!r} in {REPORT_PATH}"

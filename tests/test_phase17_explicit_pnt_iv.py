"""Phase 17 Track 34 tests for Outward-Rounded mpmath.iv Explicit Prime-Counting & Elementary Bounds."""

from __future__ import annotations

from pathlib import Path

from mpmath import iv, mp

from hl1_harness.explicit_prime_counting_iv import (
    certify_mertens_constants_iv,
    chebyshev_psi_minus_theta_enclosure_iv,
    chebyshev_theta_enclosure_iv,
    format_explicit_prime_counting_report,
    mertens_second_enclosure_iv,
    mertens_third_enclosure_iv,
    nth_prime_enclosure_dusart_iv,
    nth_prime_enclosure_rosser_schoenfeld_iv,
    nth_prime_lower_axler_iv,
    pi_enclosure_axler_iv,
    pi_enclosure_dusart_iv,
    pi_enclosure_rosser_schoenfeld_iv,
    run_explicit_prime_counting_audit,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
REPORT_PATH = REPO_ROOT / "results" / "phase17" / "explicit_prime_counting_report.md"


def test_meissel_mertens_and_exp_neg_gamma_iv() -> None:
    """Certify Meissel-Mertens M = 0.26149721284764278375... and exp(-gamma) to 35+ digits."""
    cert = certify_mertens_constants_iv(dps=50)
    assert cert.meissel_mertens_certified_digits >= 35
    assert cert.meissel_mertens_lo.startswith("0.26149721284764278375")
    assert cert.meissel_mertens_hi.startswith("0.26149721284764278375")
    assert mp.mpf(cert.meissel_mertens_lo) <= mp.mpf(cert.meissel_mertens_hi)

    assert cert.gamma_lo.startswith("0.57721566490153286060")
    assert cert.exp_neg_gamma_lo.startswith("0.56145948356688516982")
    assert cert.exp_neg_gamma_hi.startswith("0.56145948356688516982")
    assert mp.mpf(cert.exp_neg_gamma_lo) <= mp.mpf(cert.exp_neg_gamma_hi)


def test_sharpness_hierarchy_pi_and_pn_enclosures() -> None:
    """Verify Axler <= Dusart <= Rosser-Schoenfeld upper bounds on pi(x) and Dusart/Axler on p_n."""
    for x in (100_000, 1_000_000):
        rs_lo, rs_hi = pi_enclosure_rosser_schoenfeld_iv(x)
        du_lo, du_hi = pi_enclosure_dusart_iv(x)
        ax_lo, ax_hi = pi_enclosure_axler_iv(x)

        assert mp.mpf(rs_lo.a) < mp.mpf(du_lo.a)
        assert mp.mpf(ax_hi.b) < mp.mpf(du_hi.b) < mp.mpf(rs_hi.b)

    for n in (10_000, 78_498):
        rs_lo, rs_hi = nth_prime_enclosure_rosser_schoenfeld_iv(n)
        du_lo, du_hi = nth_prime_enclosure_dusart_iv(n)
        ax_lo = nth_prime_lower_axler_iv(n)
        assert mp.mpf(rs_lo.a) < mp.mpf(ax_lo.a)
        assert mp.mpf(rs_lo.a) < mp.mpf(du_lo.a) < mp.mpf(du_hi.b)


def test_deterministic_prime_audit_up_to_one_million() -> None:
    """Verify all pi(x), p_n, theta(x), psi(x), and Mertens 1st/2nd/3rd enclosures up to 1,000,000."""
    report = run_explicit_prime_counting_audit(horizon_x=1_000_000, dps=50)
    assert report.all_passed is True
    assert report.horizon_x == 1_000_000
    assert report.total_primes == 78_498
    assert report.max_prime == 999_983

    # Check exact canonical pi(x) values
    pi_by_x = {r.x: r for r in report.pi_rows}
    assert pi_by_x[1_000].exact_pi == 168
    assert pi_by_x[10_000].exact_pi == 1_229
    assert pi_by_x[100_000].exact_pi == 9_592
    assert pi_by_x[500_000].exact_pi == 41_538
    assert pi_by_x[1_000_000].exact_pi == 78_498
    assert all(r.all_enclosures_valid for r in report.pi_rows)

    # Check exact canonical p_n values
    pn_by_n = {r.n: r for r in report.pn_rows}
    assert pn_by_n[100].exact_pn == 541
    assert pn_by_n[1_000].exact_pn == 7_919
    assert pn_by_n[10_000].exact_pn == 104_729
    assert pn_by_n[50_000].exact_pn == 611_953
    assert pn_by_n[78_498].exact_pn == 999_983
    assert all(r.all_enclosures_valid for r in report.pn_rows)

    # Check Chebyshev theta(x), psi(x), and Mertens 1st/2nd/3rd across all checkpoints
    assert all(r.all_enclosures_valid for r in report.chebyshev_rows)
    assert all(r.all_enclosures_valid for r in report.mertens_rows)


def test_chebyshev_and_mertens_direct_enclosures_and_report_artifact() -> None:
    """Verify standalone helper functions, serialization, and generated Markdown report."""
    mc = certify_mertens_constants_iv(dps=50)
    m_iv = iv.mpf([mc.meissel_mertens_lo, mc.meissel_mertens_hi])
    eng_iv = iv.mpf([mc.exp_neg_gamma_lo, mc.exp_neg_gamma_hi])

    th_lo, th_hi = chebyshev_theta_enclosure_iv(1_000_000)
    assert float(mp.mpf(th_lo.a)) < 999_000.0 < float(mp.mpf(th_hi.b))

    d_lo, d_hi = chebyshev_psi_minus_theta_enclosure_iv(1_000_000)
    assert 998.0 < float(mp.mpf(d_lo.a)) < float(mp.mpf(d_hi.b)) < 1_310.0

    m2_lo, m2_hi = mertens_second_enclosure_iv(1_000_000, m_iv)
    assert 2.88 < float(mp.mpf(m2_lo.a)) < float(mp.mpf(m2_hi.b)) < 2.90

    m3_lo, m3_hi = mertens_third_enclosure_iv(1_000_000, eng_iv)
    assert 0.040 < float(mp.mpf(m3_lo.a)) < float(mp.mpf(m3_hi.b)) < 0.042

    small_rep = run_explicit_prime_counting_audit(horizon_x=10_000, dps=50)
    assert small_rep.all_passed is True
    assert small_rep.to_dict()["total_primes"] == 1_229
    assert "PASS" in format_explicit_prime_counting_report(small_rep)

    assert REPORT_PATH.exists(), f"Missing report artifact at {REPORT_PATH}"
    disk_md = REPORT_PATH.read_text(encoding="utf-8")
    for snippet in (
        "Overall Audit Verdict:** **PASS**",
        "1,000,000",
        "78,498",
        "999,983",
        "0.261497212847642783",
        "0.561459483566885169",
    ):
        assert snippet in disk_md, f"Missing {snippet!r} in {REPORT_PATH}"

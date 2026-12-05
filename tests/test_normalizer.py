"""Tests for financial term normalization and Indian number/currency formatting."""

from backend.normalizer import format_indian_number, normalize_financial_text


def test_assignment_canonical_example():
    raw = "a bit of margin rose 45 bips why oh why to 1250 crow as gmpa fell"
    res = normalize_financial_text(raw)
    assert res.normalized_text == "EBITDA margin rose 45 bps YoY to ₹1,250 crore as GNPA fell"
    assert res.post_process_ms < 100.0


def test_eight_noisy_evaluation_sentences():
    cases = [
        (
            "h d f c bank reported queue 3 f y 26 pat of rupees 16735 crores, up 11.5 percent why oh why with neem steady at 3.43 percent.",
            "HDFC Bank reported Q3 FY26 PAT of ₹16,735 crore, up 11.5% YoY with NIM steady at 3.43%.",
        ),
        (
            "standalone a bit of margin expanded 65 bips queue oh queue on lower raw material costs and better operating leverage.",
            "Standalone EBITDA margin expanded 65 bps QoQ on lower raw material costs and better operating leverage.",
        ),
        (
            "management guided for f y 27 cap ex of twenty four hundred crores, funded largely through internal accruals rather than debt.",
            "Management guided for FY27 CAPEX of ₹2,400 crore, funded largely through internal accruals rather than debt.",
        ),
        (
            "gmpa improved to one point two four percent while nmpa stood at zero point three one percent, and kasa ratio held near 38 percent.",
            "GNPA improved to 1.24% while NNPA stood at 0.31%, and CASA ratio held near 38%.",
        ),
        (
            "compare t c s, infosys, and k p i t technologies on rosey, ev by a bit of, and three year revenue kagar.",
            "Compare TCS, Infosys, and KPIT Technologies on ROCE, EV/EBITDA, and 3-year revenue CAGR.",
        ),
        (
            "dickson tech and trent outperformed nifty fifty despite f i i outflows of 8500 crores this week.",
            "Dixon Tech and Trent outperformed Nifty 50 despite FII outflows of ₹8,500 crore this week.",
        ),
        (
            "arpoo rose to rupees 245 with om growth of 22 percent y o y for bajaj fin serve and strong traction at m and m and l and t.",
            "ARPU rose to ₹245 with AUM growth of 22% YoY for Bajaj Finserv and strong traction at M&M and L&T.",
        ),
        (
            "seby and r b i commentary impacted n b f c valuations, compressing p e multiples across mid-cap lenders.",
            "SEBI and RBI commentary impacted NBFC valuations, compressing P/E multiples across mid-cap lenders.",
        ),
    ]
    for raw, expected in cases:
        res = normalize_financial_text(raw)
        assert res.normalized_text == expected
        assert res.post_process_ms < 25.0


def test_no_over_correction_in_non_financial_prose():
    safe_cases = [
        "I had a bit of coffee before the call.",
        "The crow flew over the tree due to a lack of water.",
        "Pat on the back for the great name and row.",
        "Please give me a cue for question 3.",
        "I love M&M's and chocolate.",
        "I saw an ad of a nice coffee shop yesterday.",
        "News reported a bit of rain today.",
        "The bank changed its name.",
        "He stood in a row at the bank.",
        "Up three quarters in a row.",
        "This is an ad of HDFC Bank credit card.",
        "The bank had a bit of trouble with neem trees.",
    ]
    for sentence in safe_cases:
        res = normalize_financial_text(sentence)
        assert res.normalized_text == sentence

    # Percentage ITN should work without corrupting "beats" in non-numeric contexts
    pct_res = normalize_financial_text("Revenue beats estimates by 5 percent.")
    assert pct_res.normalized_text == "Revenue beats estimates by 5%."


def test_indian_number_grouping():
    assert format_indian_number("1250") == "1,250"
    assert format_indian_number("16735") == "16,735"
    assert format_indian_number("125000") == "1,25,000"
    assert format_indian_number("12500000.50") == "1,25,00,000.50"


def test_real_whisper_error_patterns():
    assert normalize_financial_text("HDFC Bank reported Q3FY26 Pat of Rs.16735 crore, up 11.5% Why or Why with NIM steady at 3.43%.").normalized_text == (
        "HDFC Bank reported Q3 FY26 PAT of ₹16,735 crore, up 11.5% YoY with NIM steady at 3.43%."
    )
    assert normalize_financial_text("GNPA improved to 1.24% while NNPA stood at 0.31% and Gaza ratio held near 38%.").normalized_text == (
        "GNPA improved to 1.24% while NNPA stood at 0.31% and CASA ratio held near 38%."
    )
    assert normalize_financial_text("Compare TCS, Infosys, and KTIT Technologies on ROCE, EV, BIPDA and 3-year revenue KAGR.").normalized_text == (
        "Compare TCS, Infosys, and KPIT Technologies on ROCE, EV/EBITDA and 3-year revenue CAGR."
    )
    assert normalize_financial_text("Dixon Tech and Drent outperformed Nifty 50 despite FII outflows of rupees 8500 crore this week.").normalized_text == (
        "Dixon Tech and Trent outperformed Nifty 50 despite FII outflows of ₹8,500 crore this week."
    )
    assert normalize_financial_text("SEBI and RBI commentary impacted NBFC valuations, compressing PEE multiples across mid-cap lenders.").normalized_text == (
        "SEBI and RBI commentary impacted NBFC valuations, compressing P/E multiples across mid-cap lenders."
    )
    assert normalize_financial_text("P.E. of 25 looks attractive for this NBFC.").normalized_text == (
        "P/E of 25 looks attractive for this NBFC."
    )
    assert normalize_financial_text("M and M reported strong traction while revenue jumped 1,200 percent YoY.").normalized_text == (
        "M&M reported strong traction while revenue jumped 1,200% YoY."
    )
    assert normalize_financial_text("EBITDA margin expanded 45 beats YoY.").normalized_text == (
        "EBITDA margin expanded 45 bps YoY."
    )

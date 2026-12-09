from datetime import date, timedelta

from nyaya.transition.limitation import add_years, ibc_limitation, ibc_maintainability


def test_add_years_leap_day() -> None:
    assert add_years(date(2020, 2, 29), 3) == date(2023, 2, 28)


def test_plain_three_years() -> None:
    r = ibc_limitation(date(2016, 1, 1), as_of=date(2018, 1, 1))
    assert r.last_date == date(2019, 1, 1) and not r.covid_extension_applied
    assert not r.expired_as_of


def test_expiry_inside_covid_window_gets_balance_from_march_2022() -> None:
    r = ibc_limitation(date(2018, 1, 10), as_of=date(2022, 1, 1))
    balance = (date(2021, 1, 10) - date(2020, 3, 15)).days  # 301 > 90
    assert r.covid_extension_applied
    assert r.last_date == date(2022, 3, 1) + timedelta(days=balance - 1)


def test_short_balance_gets_90_day_minimum() -> None:
    r = ibc_limitation(date(2017, 3, 20), as_of=date(2022, 1, 1))  # nominal 2020-03-20
    assert r.last_date == date(2022, 3, 1) + timedelta(days=89)


def test_default_inside_window_runs_from_march_2022() -> None:
    assert ibc_limitation(date(2021, 6, 1), as_of=date(2024, 1, 1)).last_date == date(2025, 2, 28)


def test_section9_happy_path() -> None:
    m = ibc_maintainability(9, date(2025, 1, 10), 2_00_00_000, date(2025, 3, 1), date(2025, 2, 1))
    assert m.maintainable, m.blockers


def test_section9_blockers() -> None:
    m = ibc_maintainability(9, date(2025, 1, 10), 50_00_000, date(2025, 2, 5), date(2025, 2, 1))
    text = " ".join(m.blockers)
    assert not m.maintainable
    assert "threshold" in text and "10-day" in text


def test_section10a_bar() -> None:
    m = ibc_maintainability(7, date(2020, 6, 1), 5_00_00_000, date(2022, 6, 1))
    assert any("§10A" in b for b in m.blockers)


def test_old_threshold_before_march_2020() -> None:
    m = ibc_maintainability(7, date(2019, 6, 1), 5_00_000, date(2020, 1, 1))
    assert m.maintainable, m.blockers


def test_limitation_expired() -> None:
    m = ibc_maintainability(7, date(2014, 1, 1), 5_00_00_000, date(2019, 1, 1))
    assert any("Limitation expired" in b for b in m.blockers)

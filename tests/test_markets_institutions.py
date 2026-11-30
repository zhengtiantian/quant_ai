"""institutions.py: the SEC parsers, the 13F change logic and the news rules (no network)."""
import json
import time

import pytest

from markets import institutions as inst

INFOTABLE = b"""<?xml version="1.0"?>
<informationTable xmlns="http://www.sec.gov/edgar/document/thirteenf/informationtable">
  <infoTable><nameOfIssuer>ALLY FINL INC</nameOfIssuer><titleOfClass>COM</titleOfClass><cusip>02005N100</cusip>
    <value>1000</value><shrsOrPrnAmt><sshPrnamt>10</sshPrnamt><sshPrnamtType>SH</sshPrnamtType></shrsOrPrnAmt>
    <votingAuthority><Sole>10</Sole><Shared>0</Shared><None>0</None></votingAuthority></infoTable>
  <infoTable><nameOfIssuer>ALLY FINL INC</nameOfIssuer><titleOfClass>COM</titleOfClass><cusip>02005N100</cusip>
    <value>500</value><shrsOrPrnAmt><sshPrnamt>5</sshPrnamt><sshPrnamtType>SH</sshPrnamtType></shrsOrPrnAmt></infoTable>
  <infoTable><nameOfIssuer>INTEL CORP</nameOfIssuer><titleOfClass>COM</titleOfClass><cusip>458140100</cusip>
    <value>700</value><shrsOrPrnAmt><sshPrnamt>7</sshPrnamt><sshPrnamtType>SH</sshPrnamtType></shrsOrPrnAmt><putCall>Put</putCall></infoTable>
  <infoTable><nameOfIssuer>SOME CONV</nameOfIssuer><titleOfClass>NOTE</titleOfClass><cusip>000000AA0</cusip>
    <value>900</value><shrsOrPrnAmt><sshPrnamt>900</sshPrnamt><sshPrnamtType>PRN</sshPrnamtType></shrsOrPrnAmt></infoTable>
</informationTable>"""

SCHEDULE_13G = b"""<?xml version="1.0" encoding="UTF-8"?>
<edgarSubmission xmlns="http://www.sec.gov/edgar/schedule13g" xmlns:com="http://www.sec.gov/edgar/common">
 <headerData><submissionType>SCHEDULE 13G</submissionType><filerInfo><filer><filerCredentials><cik>0002100119</cik>
 </filerCredentials></filer></filerInfo></headerData>
 <formData><coverPageHeader><eventDateRequiresFilingThisStatement>03/31/2026</eventDateRequiresFilingThisStatement>
  <issuerInfo><issuerCik>0000050863</issuerCik><issuerName>Intel Corp</issuerName>
  <issuerCusips><issuerCusipNumber>458140100</issuerCusipNumber></issuerCusips></issuerInfo></coverPageHeader>
  <coverPageHeaderReportingPersonDetails><reportingPersonName>Vanguard Capital Management</reportingPersonName>
   <reportingPersonBeneficiallyOwnedAggregateNumberOfShares>327519392</reportingPersonBeneficiallyOwnedAggregateNumberOfShares>
   <classPercent>6.52</classPercent></coverPageHeaderReportingPersonDetails></formData>
</edgarSubmission>"""

SCHEDULE_13D = b"""<?xml version="1.0" encoding="UTF-8"?>
<edgarSubmission xmlns="http://www.sec.gov/edgar/schedule13D">
 <headerData><submissionType>SCHEDULE 13D/A</submissionType><filerInfo><filer><filerCredentials><cik>0001517137</cik>
 </filerCredentials></filer></filerInfo></headerData>
 <formData><coverPageHeader><amendmentNo>4</amendmentNo><dateOfEvent>11/19/2026</dateOfEvent>
  <issuerInfo><issuerCIK>0001786352</issuerCIK><issuerCusips><issuerCusipNumber>090043100</issuerCusipNumber></issuerCusips>
  <issuerName>BILL Holdings, Inc.</issuerName></issuerInfo></coverPageHeader>
  <reportingPersons>
   <reportingPersonInfo><reportingPersonCIK>0001517137</reportingPersonCIK><reportingPersonName>Starboard Value LP</reportingPersonName>
    <aggregateAmountOwned>8639900.00</aggregateAmountOwned><percentOfClass>10.0</percentOfClass></reportingPersonInfo>
   <reportingPersonInfo><reportingPersonName>STARBOARD VALUE MASTER FUND LTD</reportingPersonName>
    <aggregateAmountOwned>4597782.00</aggregateAmountOwned><percentOfClass>5.3</percentOfClass></reportingPersonInfo>
  </reportingPersons></formData>
</edgarSubmission>"""

FORM4 = b"""<?xml version="1.0"?>
<ownershipDocument><documentType>4</documentType>
 <issuer><issuerCik>0000050863</issuerCik><issuerName>INTEL CORP</issuerName><issuerTradingSymbol>INTC</issuerTradingSymbol></issuer>
 <reportingOwner><reportingOwnerId><rptOwnerCik>0001008463</rptOwnerCik><rptOwnerName>TAN LIP BU</rptOwnerName></reportingOwnerId>
  <reportingOwnerRelationship><isDirector>1</isDirector><isOfficer>1</isOfficer><officerTitle>CEO</officerTitle></reportingOwnerRelationship>
 </reportingOwner>
 <aff10b5One>0</aff10b5One>
 <nonDerivativeTable><nonDerivativeTransaction>
  <transactionDate><value>2026-11-02</value></transactionDate>
  <transactionCoding><transactionCode>P</transactionCode></transactionCoding>
  <transactionAmounts><transactionShares><value>150000</value></transactionShares>
   <transactionPricePerShare><value>64.7312</value></transactionPricePerShare>
   <transactionAcquiredDisposedCode><value>A</value></transactionAcquiredDisposedCode></transactionAmounts>
  <postTransactionAmounts><sharesOwnedFollowingTransaction><value>1464669</value></sharesOwnedFollowingTransaction></postTransactionAmounts>
 </nonDerivativeTransaction>
 <nonDerivativeHolding><postTransactionAmounts><sharesOwnedFollowingTransaction><value>16471</value></sharesOwnedFollowingTransaction>
 </postTransactionAmounts></nonDerivativeHolding></nonDerivativeTable>
</ownershipDocument>"""


def test_infotable_sums_a_position_across_managers_and_skips_bonds():
    rows = inst.parse_infotable(INFOTABLE)
    assert rows[("02005N100", "")]["shares"] == 15 and rows[("02005N100", "")]["value"] == 1500
    assert rows[("458140100", "Put")]["shares"] == 7
    assert ("000000AA0", "") not in rows


def test_a_book_filed_in_thousands_is_scaled_to_dollars():
    h = {("A", ""): {"shares": 10_259_844, "value": 124_452}, ("B", ""): {"shares": 6_830_230, "value": 95_487},
         ("C", "Call"): {"shares": 100, "value": 5}}
    assert inst.scale_thousands(h) and h[("A", "")]["value"] == 124_452_000
    dollars = {("A", ""): {"shares": 10, "value": 1000}}
    assert not inst.scale_thousands(dollars) and dollars[("A", "")]["value"] == 1000


def test_schedule_13g_and_13d():
    g = inst.parse_ownership(SCHEDULE_13G)
    assert (g["issuer_cik"], g["pct"], g["filer_cik"], g["event_date"]) == (50863, 6.52, 2100119, "2026-03-31")
    assert g["filer_name"] == "Vanguard Capital Management"
    d = inst.parse_ownership(SCHEDULE_13D)
    assert (d["issuer_cik"], d["pct"], d["amendment_no"], d["filer_name"]) == (1786352, 10.0, 4, "Starboard Value LP")
    assert d["form"] == "SCHEDULE 13D/A" and d["shares"] == 8639900


def test_form4_open_market_buy():
    f = inst.parse_form4(FORM4)
    assert f["ticker"] == "INTC" and not f["plan"]
    assert f["owners"][0]["name"] == "TAN LIP BU" and inst.owner_title(f["owners"][0]) == "CEO"
    assert f["txs"] == [{"date": "2026-11-02", "code": "P", "shares": 150000.0, "price": 64.7312, "ad": "A", "after": 1464669.0}]


@pytest.mark.parametrize("now,before,has,expect", [
    (10, 0, True, "new"), (0, 10, True, "exited"), (15, 10, True, "added"), (5, 10, True, "trimmed"),
    (10, 10, True, "held"), (10, None, False, "held"),
])
def test_change_status(now, before, has, expect):
    assert inst.change_status(now, before, has)[0] == expect


@pytest.mark.parametrize("title,actor,direction", [
    ("Michael Burry closes his Nasdaq bets and shifts to value, but still plans an Nvidia short", "burry", -1),
    ("John Paulson's Hedge Fund Opens New Bet On Calvin Klein Owner PVH With $46 Million Stake, Dumps Alphabet", "paulson", -1),
    ("Greg Abel Grew Berkshire Hathaway's Alphabet Stake by 83% Last Quarter", "berkshire", 1),
    ("Muddy Waters takes short position in AppLovin", "muddy_waters", -1),
    ("Elliott builds $4 billion stake in PepsiCo, pushes for overhaul", "elliott", 1),
    ("Short seller Hunterbrook targets lender over loan book", "hunterbrook", -1),
    ("Starboard Value nominates directors at Autodesk", "starboard", 1),
    ("George Soros and 49 Other Big Funds Bought Intel Last Quarter, While 15 Sold. Who's Right?", "soros", 1),
    ("SpaceX Stock Lands in Stanley Druckenmiller's Duquesne Portfolio", "druckenmiller", 1),
])
def test_news_rules_find_actor_and_direction(title, actor, direction):
    c = inst.classify_news(title)
    assert c and c["actor"] == actor and c["direction"] == direction


@pytest.mark.parametrize("title", [
    "Berkshire Hathaway heads for 10th consecutive winning day. What's driving the stock",
    "Tepper's Panthers cut veteran linebacker",
    "3 Berkshire Hathaway Holdings to Buy While They Sit at Least 15% Below Their Highs",
    "Dalio warns of debt crisis",
    "Chip stocks in short supply of buyers",
    "How to Invest Like Warren Buffett: Billionaire Investor",
    "$1,000 Invested in Berkshire Hathaway Stock 10 Years Ago Is Worth About $3,650. Where Will It Be in 2036?",
])
def test_news_rules_skip_noise(title):
    assert inst.classify_news(title) is None


def test_a_title_names_the_company_not_just_the_tag():
    assert inst.title_names("Intel CEO buys $9.7 million of shares", "INTC", "INTEL CORP")
    assert inst.title_names("Burry adds to $ADBE", "ADBE", "Adobe Inc.")
    assert inst.title_names("Taiwan Semiconductor gains", "TSM", "Taiwan Semiconductor Manufacturing Co Ltd")
    assert not inst.title_names("Paulson dumps Alphabet", "AMZN", "AMAZON COM INC")
    assert not inst.title_names("All in on chips", "ALL", "ALLSTATE CORP")


def _db(tmp_path):
    p = tmp_path / "institutions.db"
    inst._agg_cache.clear()
    return p


def _seed_13f(p, cik, period, filed, rows):
    def write(c):
        c.execute("INSERT INTO f13_filings(accession, cik, form, period, filed, positions, total_value, loaded_at) "
                  "VALUES (?,?,?,?,?,?,?,?)", (f"{cik}-{period}", cik, "13F-HR", period, filed, len(rows), 0, time.time()))
        c.executemany("INSERT INTO f13_holdings(cik, period, cusip, put_call, issuer, title, shares, value) VALUES (?,?,?,?,?,?,?,?)",
                      [(cik, period, cu, pc, iss, "COM", sh, v) for cu, pc, iss, sh, v in rows])
    inst._write(p, write)
    time.sleep(0.01)


def test_fund_positions_and_moves(tmp_path):
    p = _db(tmp_path)
    berk = 1067983
    _seed_13f(p, berk, "2026-06-30", "2026-08-14", [("458140100", "", "INTEL CORP", 100, 1000), ("111111111", "", "OLD CO", 50, 9000)])
    _seed_13f(p, berk, "2026-09-30", "2026-11-14", [("458140100", "", "INTEL CORP", 200, 2500), ("222222222", "", "NEW CO", 10, 7500)])
    inst._write(p, lambda c: c.executemany("INSERT INTO cusip_map(cusip, ticker, checked_at) VALUES (?,?,?)",
                                           [("458140100", "INTC", 0), ("111111111", "OLDC", 0), ("222222222", "NEWC", 0)]))
    pos = inst.fund_positions("INTC", p)
    assert len(pos) == 1 and pos[0]["status"] == "added" and pos[0]["change_pct"] == pytest.approx(100)
    assert pos[0]["pct_book"] == pytest.approx(25) and pos[0]["quarter"] == "Q3 2026"
    moves = {m["ticker"]: m["status"] for m in inst.fund_moves(berk, p)}
    assert moves == {"INTC": "added", "OLDC": "exited", "NEWC": "new"}
    s = inst.summaries(["INTC"], p)["INTC"]
    assert s["funds"]["holders"] == 1 and s["funds"]["added"] == 1


def test_feed_puts_a_followed_insider_buy_and_a_fund_stake(tmp_path, monkeypatch):
    p = _db(tmp_path)
    today = time.strftime("%Y-%m-%d")
    inst._write(p, lambda c: c.execute(
        "INSERT INTO insider_tx(accession, seq, ticker, owner, title, tx_date, code, shares, price, plan, filed, url, first_seen) "
        "VALUES ('a1', 0, 'INTC', 'Tan Lip Bu', 'CEO', ?, 'P', 150000, 64.73, 0, ?, 'u', 0)", (today, today)))
    inst._write(p, lambda c: c.execute(
        "INSERT INTO ownership(accession, form, filed, issuer_cik, issuer_name, ticker, filer_cik, filer_name, pct, url, first_seen) "
        "VALUES ('a2', 'SCHEDULE 13D/A', ?, 1786352, 'BILL Holdings', 'BILL', 1517137, 'Starboard', 10.0, 'u', 0)", (today,)))
    inst._write(p, lambda c: c.execute(
        "INSERT INTO insider_tx(accession, seq, ticker, owner, title, tx_date, code, shares, price, plan, filed, url, first_seen) "
        "VALUES ('a3', 0, 'INTC', 'Plan Buyer', 'VP', ?, 'P', 1000, 77.0, 0, ?, 'u', 0)", (today, today)))
    out = inst.feed(30, "all", p, followed=["INTC"])
    assert not any(i["actor"] == "Plan Buyer" for i in out["items"])          # $77K: a routine plan purchase
    kinds = {(i["kind"], tuple(i["symbols"])) for i in out["items"]}
    assert ("insider", ("INTC",)) in kinds and ("stake", ("BILL",)) in kinds
    inst._write(p, lambda c: c.execute(
        "INSERT INTO inst_news(url, date, title, actor, actor_name, actor_kind, direction, symbols, first_seen) "
        "VALUES ('n1', ?, 'Cathie Wood buys Intel', 'ark', 'ARK', 'fund', 1, '[\"INTC\"]', 0)", (today,)))
    latest = inst.summaries(["INTC"], p)["INTC"]["latest"]
    assert latest["kind"] == "insider_buy" and latest["who"] == "Tan Lip Bu"      # outranks a same-day fund headline
    mine = inst.feed(30, "mine", p, followed=["INTC"])
    assert {i["kind"] for i in mine["items"]} == {"insider", "news"}          # the BILL stake is not a followed stock
    buy = next(i for i in mine["items"] if i["kind"] == "insider")
    assert buy["direction"] == 1 and "bought" in buy["text"] and json.dumps(buy)


def test_routes_answer_locally_and_refuse_remote(tmp_path, monkeypatch):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from markets import analysts, institutions_api
    p = _db(tmp_path)
    monkeypatch.setattr(inst, "DB_PATH", p)
    monkeypatch.setattr(analysts, "followed_symbols", lambda *a, **k: ["INTC"])
    app = FastAPI()
    app.include_router(institutions_api.router)
    c = TestClient(app, client=("127.0.0.1", 50000))
    for url in ("/api/markets/institutions/summary", "/api/markets/institutions/feed?days=7&scope=mine",
                "/api/markets/institutions/INTC"):
        r = c.get(url)
        assert r.status_code == 200 and r.json()["status"] == "success", url
    assert "INTC" in c.get("/api/markets/institutions/summary").json()["symbols"]
    remote = TestClient(app, client=("203.0.113.9", 50000))
    assert remote.get("/api/markets/institutions/summary").status_code == 403

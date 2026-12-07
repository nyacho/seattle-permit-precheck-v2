"""End-to-end test of the document check: loads index.html in headless Chrome, uploads the sample
application (Word) and plan set (PDF), and checks what the page reports.

Usage (from the project folder):
    pip install playwright && python -m playwright install chromium
    python tests/document_check_test.py
The page loads pdf.js and mammoth from cdnjs, so this needs an internet connection.
"""
import asyncio, pathlib, sys
from playwright.async_api import async_playwright

ROOT = pathlib.Path(__file__).resolve().parents[1]
FILES = [str(ROOT / "samples" / "Sample_Application_DADU.docx"), str(ROOT / "samples" / "Sample_Plan_Set_DADU.pdf")]
EXPECT = {
    "fields": {"OriginalAddress1": "5123 EXAMPLE AVE NE", "PermitClass": "Single Family/Duplex", "PermitTypeDesc": "New",
               "Zoning": "NR3", "EstProjectCost": "285000", "HousingUnitsAdded": "1"},
    "missing": ["Building cross sections", "Drainage and Wastewater Control (DWC) plan", "King County Sewage Treatment Capacity Charge form"],
    "found": ["Site / plot plan", "Floor plan(s)", "Statement of Financial Responsibility form"],
    "mistakes": ["A different address appears on the drawings", "The address is missing from 2 sheets", "No Energy Code compliance path on the drawings"],
}

async def main():
    async with async_playwright() as p:
        b = await p.chromium.launch()
        pg = await b.new_page()
        errs = []
        pg.on("pageerror", lambda e: errs.append(str(e)))
        await pg.goto((ROOT / "index.html").as_uri())
        await pg.set_input_files("#docIn", FILES)
        await pg.wait_for_function("!document.getElementById('docCard').hidden", timeout=60000)
        res = await pg.evaluate("""() => ({ draft: getDraft(),
            rows: [...document.querySelectorAll('#docList .ck')].map(li => [li.querySelector('.chip')?.textContent, li.querySelector('.t')?.textContent]),
            mistakes: [...document.querySelectorAll('#docMistakes .ck')].map(li => [li.querySelector('.chip')?.textContent, li.querySelector('.t')?.textContent]) })""")
        await b.close()
    fails = []
    for k, v in EXPECT["fields"].items():
        if res["draft"].get(k) != v: fails.append(f"field {k}: got {res['draft'].get(k)!r}, expected {v!r}")
    status = {t: c for c, t in res["rows"]}
    fails += [f"{t}: expected Missing, got {status.get(t)}" for t in EXPECT["missing"] if status.get(t) != "Missing"]
    fails += [f"{t}: expected Found, got {status.get(t)}" for t in EXPECT["found"] if status.get(t) != "Found"]
    mk = {t: c for c, t in res["mistakes"]}
    fails += [f"mistake not flagged: {t}" for t in EXPECT["mistakes"] if mk.get(t) != "Fix"]
    fails += [f"page error: {e}" for e in errs]
    print("\n".join(fails) if fails else "All document-check assertions passed.")
    sys.exit(1 if fails else 0)

asyncio.run(main())

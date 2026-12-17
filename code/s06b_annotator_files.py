"""Make the Etherscan recording sheet for the 61 DBSCAN outliers (one annotator).

The annotator (first author) only copies what Etherscan shows: the public name tag and the label chips.
No judgement is asked for; categories are assigned afterwards by the fixed rule in s06c_label_categories.py.
Output: annotation/s06_etherscan_61.xlsx. Values already typed in an earlier sheet are carried over.
The instructions (GUIDE) are in Thai, the recorder's language. In short: copy the name tag (also the start of the
browser tab title) and every label chip near it, write "-" if there is none, ignore "Funded By", private name
tags and counterparties in the transaction list, put ENS names and anything else in notes, and fill in the date.
The script refuses to overwrite a sheet that already exists, so a filled-in sheet cannot be lost.
"""
import os, sys
import pandas as pd
from openpyxl import load_workbook
from openpyxl.styles import Font, PatternFill
from common import RESULTS

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(RESULTS, "s06_entity_verification_sheet.csv")
LABELS = os.path.join(RESULTS, "s03_reference_labels.csv")
OUTDIR = os.path.join(HERE, "..", "annotation")
OUT = os.path.join(OUTDIR, "s06_etherscan_61.xlsx")
EARLIER = os.path.join(OUTDIR, "s06_annotator1.xlsx")      # first sheet (115 rows), partly filled

GUIDE = [
    "วิธีกรอก: คัดลอกสิ่งที่ Etherscan แสดงเท่านั้น ไม่ต้องตัดสินใจหรือเลือกประเภท",
    "",
    "1. คลิกลิงก์ในคอลัมน์ etherscan_url",
    "2. name_tag: ดูชื่อบนแถบแท็บของเบราว์เซอร์ (ชื่อหน้าเว็บ)",
    "   - ถ้าชื่อหน้าเว็บขึ้นต้นด้วยชื่อ แล้วตามด้วย | Address: ...  ชื่อนั้นคือ name tag",
    "   - ชื่อเดียวกันจะแสดงอยู่ใต้เลข Address ด้านบนของหน้าด้วย",
    "   - คัดลอกตามตัวอักษร ถ้าไม่มีชื่อ ให้พิมพ์  -  (ขีด)",
    "3. label_chips: ป้ายเล็ก ๆ ที่อยู่ใกล้ชื่อด้านบนของหน้า คัดลอกทุกป้าย คั่นด้วย ;  ถ้าไม่มี ให้พิมพ์  -",
    "4. อย่านำมาใส่ (ไม่ใช่ชื่อของ address นี้):",
    "   - Funded By = คนที่โอนเงินมาให้",
    "   - Private Name Tags (+ Add) = โน้ตส่วนตัวของผู้ใช้ Etherscan",
    "   - ชื่อในตารางธุรกรรมด้านล่าง = คู่ค้า",
    "5. notes: สิ่งอื่นที่เห็น เช่น ชื่อ ENS (.eth), ข้อความเตือนของ Etherscan (จดตามที่เห็น)",
    "6. ใช้เฉพาะข้อมูลที่ Etherscan แสดง ห้ามเดาว่าทำผิดกฎหมาย",
    "",
    "วันที่บันทึก (กรอกวันที่เปิดดู):",
    "",
    "เสร็จแล้ว save แล้วส่งคืน ประเภทจะถูกจัดด้วยกฎใน s06c_label_categories.py",
]


def main():
    if os.path.exists(OUT):
        sys.exit(f"{OUT} already exists; it may hold recorded labels. Move it away first to make a new sheet.")
    E = pd.read_csv(SRC)
    L = pd.read_csv(LABELS)
    out = set(L.loc[L.dbscan_label == -1, "from_address"])
    T = E[E.from_address.isin(out)].sort_values("total_sent_eth", ascending=False).reset_index(drop=True)
    assert len(T) == 61, len(T)
    T.insert(0, "row", range(1, len(T) + 1))
    T = T[["row", "from_address", "etherscan_url", "tx_count", "total_sent_eth", "avg_gas_price_gwei"]].copy()
    T["total_sent_eth"] = T.total_sent_eth.round(4)
    T["avg_gas_price_gwei"] = T.avg_gas_price_gwei.round(2)
    T["name_tag"] = ""; T["label_chips"] = ""; T["notes"] = ""
    if os.path.exists(EARLIER):                                   # carry over anything already typed
        P = pd.read_excel(EARLIER, sheet_name="annotator1").set_index("from_address")
        for i, a in T.from_address.items():
            if a in P.index and pd.notna(P.at[a, "public_label"]):
                v = str(P.at[a, "public_label"]).strip()
                T.at[i, "name_tag"] = "-" if v.lower() == "no public label" else v
                T.at[i, "notes"] = "กรอกไว้จากไฟล์ก่อน โปรดตรวจซ้ำตามข้อ 2"
    os.makedirs(OUTDIR, exist_ok=True)
    with pd.ExcelWriter(OUT) as xw:
        pd.DataFrame({"": GUIDE}).to_excel(xw, sheet_name="วิธีกรอก", index=False, header=False)
        T.to_excel(xw, sheet_name="etherscan", index=False)
    wb = load_workbook(OUT)
    ws = wb["etherscan"]
    hdr = {c.value: c.column_letter for c in ws[1]}
    fill = PatternFill("solid", fgColor="FFF2CC")
    for c in ws[1]:
        c.font = Font(bold=True)
    for h in ("name_tag", "label_chips", "notes"):
        for r in range(1, ws.max_row + 1):
            ws[f"{hdr[h]}{r}"].fill = fill
    for r in range(2, ws.max_row + 1):
        cell = ws[f"{hdr['etherscan_url']}{r}"]
        cell.hyperlink = cell.value
        cell.font = Font(color="0563C1", underline="single")
    for h, w in dict(row=5, from_address=44, etherscan_url=22, tx_count=8, total_sent_eth=13, avg_gas_price_gwei=10,
                     name_tag=30, label_chips=34, notes=40).items():
        ws.column_dimensions[hdr[h]].width = w
    ws.freeze_panes = "C2"
    g = wb["วิธีกรอก"]
    g.column_dimensions["A"].width = 100
    g.column_dimensions["B"].width = 20
    g["A1"].font = Font(bold=True, size=13)
    r_date = GUIDE.index("วันที่บันทึก (กรอกวันที่เปิดดู):") + 1
    g[f"A{r_date}"].font = Font(bold=True)
    g[f"B{r_date}"].fill = fill
    wb.active = 0
    wb.save(OUT)
    print("saved", OUT, len(T), "rows; carried over:", int((T.notes != "").sum()))


if __name__ == "__main__":
    main()

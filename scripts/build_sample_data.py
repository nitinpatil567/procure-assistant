"""Builds the sample dataset in ``procure_assistant/sample/data``.

Everything here is INVENTED: the projects, vendors, people, prices and document numbers
do not describe any real company or job. Quantities are derived from each project's
headcount and area with fixed rules, so every total in the files agrees with the lines
beneath it and the dataset is identical on every run.

    uv run python scripts/build_sample_data.py
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

OUT = Path(__file__).resolve().parent.parent / "procure_assistant" / "sample" / "data"

CATEGORIES = [
    ("cat1", "Civil & Interiors", [("sub101", "Partitions"), ("sub102", "Flooring"), ("sub103", "Ceilings")]),
    ("cat2", "MEP", [("sub201", "Electrical"), ("sub202", "HVAC"), ("sub203", "Fire Safety")]),
    ("cat3", "Furniture", [("sub301", "Workstations"), ("sub302", "Seating"), ("sub303", "Storage")]),
    ("cat4", "IT & AV", [("sub401", "Networking"), ("sub402", "Audio Visual")]),
]
SUB_NAME = {sub: name for _, _, subs in CATEGORIES for sub, name in subs}
SUB_CATEGORY = {sub: (cat, cat_name) for cat, cat_name, subs in CATEGORIES for sub, _ in subs}

# code, name, sub-category, unit, cost per unit (COGS), selling price per unit (GSV), make, HSN
SKUS = [
    ("PT-GYP-75", "Gypsum partition 75 mm, double layer", "sub101", "sqm", 1450, 1980, "Gyptec", "6809"),
    ("PT-GLS-12", "Toughened glass partition 12 mm", "sub101", "sqm", 5200, 6900, "Clearline", "7007"),
    ("PT-ACO-100", "Acoustic partition 100 mm, STC 50", "sub101", "sqm", 2350, 3150, "Gyptec", "6809"),
    ("FL-CPT-NY6", "Nylon 6,6 carpet tile 500 x 500", "sub102", "sqm", 1650, 2250, "Loomcraft", "5703"),
    ("FL-VIN-2MM", "Luxury vinyl plank 2 mm", "sub102", "sqm", 980, 1380, "Floorwise", "3918"),
    ("FL-RAF-600", "Raised access floor 600 x 600", "sub102", "sqm", 3100, 3950, "Accessdeck", "7308"),
    ("CL-MF-600", "Mineral fibre ceiling tile 600 x 600", "sub103", "sqm", 720, 990, "Skytile", "6806"),
    ("CL-GYP-PL", "Gypsum plain ceiling", "sub103", "sqm", 610, 860, "Gyptec", "6809"),
    ("CL-BAF-AC", "Acoustic baffle ceiling", "sub103", "sqm", 2900, 3850, "Quietform", "6806"),
    ("EL-LED-36W", "LED panel light 36 W, 600 x 600", "sub201", "nos", 1850, 2480, "Lumina", "9405"),
    ("EL-DB-12W", "Distribution board 12-way TPN", "sub201", "nos", 14500, 18900, "Switchgear One", "8537"),
    ("EL-RWY-100", "Floor raceway 100 mm", "sub201", "m", 540, 760, "Cableway", "7308"),
    ("HV-VRF-10HP", "VRF outdoor unit 10 HP", "sub202", "nos", 285000, 342000, "Coolstream", "8415"),
    ("HV-CAS-2TR", "Cassette indoor unit 2 TR", "sub202", "nos", 42000, 52500, "Coolstream", "8415"),
    ("HV-DCT-GI", "GI ducting 24 gauge", "sub202", "sqm", 780, 1040, "Ductline", "7308"),
    ("FS-SPR-PEN", "Pendent sprinkler 68 C", "sub203", "nos", 310, 450, "Safeflow", "8424"),
    ("FS-SMK-ADR", "Addressable smoke detector", "sub203", "nos", 1450, 1980, "Safeflow", "8531"),
    ("WS-LIN-1200", "Linear workstation 1200 x 600", "sub301", "nos", 14800, 19500, "Deskline", "9403"),
    ("WS-HAT-1500", "Height-adjustable desk 1500 x 750", "sub301", "nos", 31500, 41000, "Deskline", "9403"),
    ("ST-TSK-MESH", "Mesh task chair with lumbar support", "sub302", "nos", 7900, 11200, "Sitwell", "9401"),
    ("ST-MTG-CANT", "Cantilever meeting chair", "sub302", "nos", 6200, 8600, "Sitwell", "9401"),
    ("SG-PED-3D", "Mobile pedestal, 3 drawer", "sub303", "nos", 4300, 5900, "Deskline", "9403"),
    ("SG-LKR-4T", "Steel locker, 4 tier", "sub303", "nos", 9800, 13200, "Stowaway", "9403"),
    ("NW-CAT6A-BOX", "Cat 6A cable, 305 m box", "sub401", "box", 16800, 21500, "Linkwire", "8544"),
    ("NW-SW-48P", "48-port PoE access switch", "sub401", "nos", 148000, 176000, "Netforge", "8517"),
    ("AV-DSP-75", "75-inch meeting room display", "sub402", "nos", 118000, 142000, "Viewmark", "8528"),
    ("AV-VC-BAR", "Video conferencing bar", "sub402", "nos", 96000, 119000, "Viewmark", "8517"),
]
SKU = {row[0]: dict(zip(("code", "name", "sub", "uom", "cogs", "gsv", "make", "hsn"), row)) for row in SKUS}

# Vendor per sub-category: name, city, and the cost the buyer achieved against the
# estimator's cost (below 1.0 is a saving, above 1.0 an overrun).
VENDORS = {
    "sub101": ("v11", "Kestrel Interiors Pvt Ltd", "Bengaluru", 0.97),
    "sub102": ("v12", "Bluepeak Flooring Co", "Mumbai", 0.95),
    "sub103": ("v11", "Kestrel Interiors Pvt Ltd", "Bengaluru", 0.99),
    "sub201": ("v13", "Voltline Electricals", "Pune", 1.03),
    "sub202": ("v14", "Arctic Air Systems", "Chennai", 1.06),
    "sub203": ("v15", "Sentry Fire Engineering", "Hyderabad", 0.98),
    "sub301": ("v16", "Oakframe Furniture", "Bengaluru", 0.93),
    "sub302": ("v17", "Seatwell Ergonomics", "Gurugram", 0.96),
    "sub303": ("v16", "Oakframe Furniture", "Bengaluru", 0.98),
    "sub401": ("v18", "Gridlink Networks", "Hyderabad", 1.01),
    "sub402": ("v19", "Clearview AV Solutions", "Mumbai", 0.99),
}
ALTERNATE_BIDDERS = {
    "sub301": [("v21", "Formline Systems"), ("v22", "Urban Desk Works")],
    "sub302": [("v21", "Formline Systems"), ("v23", "Perch Seating")],
    "sub102": [("v24", "Tessera Floors"), ("v25", "Groundwork Surfaces")],
    "sub202": [("v26", "Zephyr Climate"), ("v27", "Polar HVAC Projects")],
}

PROJECTS = [
    dict(id="p101", name="Meridian Tech Park", location="Bengaluru", studio="Bengaluru", stage="PR",
         wbs="MTP-26-0101", floors=[("L4", 280), ("L5", 240)], area=48500, working="Hybrid",
         created="2026-02-03T09:15:00Z", updated="2026-06-18T11:40:00Z",
         revisions=[("r1011", "R0", "ARCHIVED", 0.94, "Priya Nair", "2026-02-10T10:00:00Z"),
                    ("r1012", "R1", "APPROVED", 1.0, "Priya Nair", "2026-03-02T15:30:00Z")],
         published="r1012"),
    dict(id="p102", name="Harbourline Bank HQ", location="Mumbai", studio="Mumbai", stage="BOQ",
         wbs="HBH-26-0102", floors=[("L10", 260), ("L11", 250), ("L12", 210)], area=72000, working="Office first",
         created="2026-03-12T08:45:00Z", updated="2026-06-20T16:05:00Z",
         revisions=[("r1021", "R0", "ARCHIVED", 0.9, "Daniel Fernandes", "2026-03-20T12:00:00Z"),
                    ("r1022", "R1", "APPROVED", 1.0, "Daniel Fernandes", "2026-04-14T09:20:00Z"),
                    ("r1023", "R2", "APPROVAL_PENDING", 1.06, "Priya Nair", "2026-06-11T17:10:00Z")],
         published="r1022"),
    dict(id="p103", name="Cedar Labs R&D Centre", location="Hyderabad", studio="Hyderabad", stage="ESTIMATION",
         wbs="CLR-26-0103", floors=[("L2", 310)], area=30000, working="Office first",
         created="2026-05-22T10:30:00Z", updated="2026-06-21T13:25:00Z",
         revisions=[("r1031", "R0", "DRAFT", 1.0, "Daniel Fernandes", "2026-06-02T11:00:00Z")],
         published=None),
    dict(id="p104", name="Northgate Co-working Hub", location="Gurugram", studio="Delhi NCR", stage="PACKAGE",
         wbs="NCH-26-0104", floors=[("L1", 200), ("L2", 180)], area=36000, working="Flexible",
         created="2026-01-19T07:50:00Z", updated="2026-06-19T10:10:00Z",
         revisions=[("r1041", "R0", "ARCHIVED", 0.97, "Priya Nair", "2026-01-28T14:00:00Z"),
                    ("r1042", "R1", "APPROVED", 1.0, "Priya Nair", "2026-02-20T16:45:00Z")],
         published="r1042"),
    dict(id="p105", name="Lakeside Clinic Refurbishment", location="Pune", studio="Mumbai", stage="COMPLETED",
         wbs="LCR-25-0105", floors=[("G", 90)], area=14000, working="Office first",
         created="2025-08-04T09:00:00Z", updated="2026-03-27T12:00:00Z",
         revisions=[("r1051", "R0", "APPROVED", 1.0, "Daniel Fernandes", "2025-08-20T10:15:00Z")],
         published="r1051"),
]

# What happens to each sub-category's package, per project that has reached packaging.
# status, has SAP PR number, has SAP PO number
PACKAGE_PLAN = {
    "p101": {"sub101": "PR+PO", "sub102": "PR+PO", "sub103": "PR+PO", "sub201": "PR+PO", "sub202": "FINANCE",
             "sub203": "PR+PO", "sub301": "PR+PO", "sub302": "PR", "sub303": "FINANCE", "sub402": "CREATED"},
    "p104": {"sub101": "CREATED", "sub102": "CREATED", "sub103": "CREATED", "sub301": "CREATED",
             "sub302": "CREATED", "sub203": "REJECTED"},
    "p105": {sub: "CLOSED" for sub in SUB_NAME},
}
STATUS = {"PR+PO": "PR", "PR": "PR", "FINANCE": "FINANCE_APPROVAL_PENDING", "CREATED": "CREATED",
          "REJECTED": "REJECTED", "CLOSED": "CLOSED"}


def whole(value: float) -> int:
    return max(1, int(round(value)))


def lines_for(project: dict, factor: float) -> list[dict]:
    """Estimate lines for one revision: floor, room type, SKU and quantity."""
    floors, total_hc = project["floors"], sum(hc for _, hc in project["floors"])
    area_each = project["area"] / len(floors)
    rows: list[tuple[int, str, str, str, float]] = []

    def add(index: int, floor: str, room: str, sku: str, qty: float) -> None:
        rows.append((index, floor, room, sku, qty * factor))

    for index, (floor, hc) in enumerate(floors, start=1):
        meeting, cabins = whole(hc / 40), whole(hc / 60)
        add(index, floor, "Open Office", "WS-LIN-1200", hc * 0.85)
        add(index, floor, "Open Office", "WS-HAT-1500", hc * 0.15)
        add(index, floor, "Open Office", "ST-TSK-MESH", hc)
        add(index, floor, "Open Office", "SG-PED-3D", hc * 0.5)
        add(index, floor, "Open Office", "FL-CPT-NY6", area_each * 0.055)
        add(index, floor, "Open Office", "CL-MF-600", area_each * 0.055)
        add(index, floor, "Open Office", "EL-LED-36W", area_each / 95)
        add(index, floor, "Open Office", "EL-RWY-100", hc * 1.2)
        add(index, floor, "Meeting Room", "PT-GLS-12", meeting * 18)
        add(index, floor, "Meeting Room", "PT-ACO-100", meeting * 22)
        add(index, floor, "Meeting Room", "ST-MTG-CANT", meeting * 8)
        add(index, floor, "Meeting Room", "AV-DSP-75", meeting)
        add(index, floor, "Meeting Room", "AV-VC-BAR", meeting)
        add(index, floor, "Meeting Room", "CL-BAF-AC", meeting * 20)
        add(index, floor, "Meeting Room", "FL-CPT-NY6", meeting * 20)
        add(index, floor, "Cabin", "PT-GYP-75", cabins * 28)
        add(index, floor, "Cabin", "WS-HAT-1500", cabins)
        add(index, floor, "Cabin", "ST-TSK-MESH", cabins)
        add(index, floor, "Cabin", "FL-VIN-2MM", cabins * 12)
        add(index, floor, "Floor Services", "HV-VRF-10HP", area_each / 6000)
        add(index, floor, "Floor Services", "HV-CAS-2TR", area_each / 450)
        add(index, floor, "Floor Services", "HV-DCT-GI", area_each * 0.012)
        add(index, floor, "Floor Services", "FS-SPR-PEN", area_each / 110)
        add(index, floor, "Floor Services", "FS-SMK-ADR", area_each / 400)
        add(index, floor, "Floor Services", "EL-DB-12W", 2)
        if index == 1:
            add(index, floor, "Reception", "FL-VIN-2MM", 80)
            add(index, floor, "Reception", "CL-GYP-PL", 80)
            add(index, floor, "Reception", "EL-LED-36W", 12)
            add(index, floor, "Server Room", "FL-RAF-600", 40)
            add(index, floor, "Server Room", "NW-SW-48P", total_hc / 40)
            add(index, floor, "Server Room", "NW-CAT6A-BOX", total_hc / 8)
        if index == len(floors):
            add(index, floor, "Cafeteria", "FL-VIN-2MM", area_each * 0.008)
            add(index, floor, "Cafeteria", "CL-GYP-PL", area_each * 0.008)
            add(index, floor, "Cafeteria", "SG-LKR-4T", total_hc / 20)

    lines = []
    for index, floor, room, code, qty in rows:
        sku = SKU[code]
        quantity = whole(qty)
        buffer = int(round(quantity * 0.03)) if sku["uom"] in ("sqm", "m") else 0
        total_quantity = quantity + buffer
        lines.append({"floorIndex": index, "floor": floor, "room": room, "sku": code, "sub": sku["sub"],
                      "quantity": quantity, "bufferQuantity": buffer, "totalQuantity": total_quantity,
                      "gsv": total_quantity * sku["gsv"], "cogs": total_quantity * sku["cogs"]})
    return lines


def estimate_line(line: dict) -> dict:
    sku = SKU[line["sku"]]
    return {"skuId": line["sku"], "itemId": sku["name"], "quantity": line["quantity"],
            "bufferQuantity": line["bufferQuantity"], "totalQuantity": line["totalQuantity"],
            "sellingPrice": sku["gsv"], "targetPrice": sku["cogs"]}


def parts(lines: list[dict], key) -> list[dict]:
    grouped: dict[str, list[dict]] = defaultdict(list)
    for line in lines:
        grouped[key(line)].append(line)
    return [{"name": name, "total": sum(l["gsv"] for l in rows), "totalSkus": len({l["sku"] for l in rows}),
             "status": "ACTIVE", "items": [estimate_line(l) for l in rows]}
            for name, rows in grouped.items()]


def build() -> dict[str, object]:
    catalogue = {
        "categories": [{"id": cat, "name": name} for cat, name, _ in CATEGORIES],
        "subCategories": {cat: [{"id": sub, "name": name} for sub, name in subs] for cat, _, subs in CATEGORIES},
        "skus": [{"id": s["code"], "code": s["code"], "name": s["name"],
                  "description": f"{s['name']} ({s['make']})", "UOM": s["uom"], "status": "ACTIVE",
                  "basicPrice": s["cogs"], "cogsPrice": s["cogs"], "gsvPrice": s["gsv"],
                  "nsv": s["gsv"] - s["cogs"], "hsnCode": s["hsn"], "make": s["make"],
                  "category": {"id": SUB_CATEGORY[s["sub"]][0], "name": SUB_CATEGORY[s["sub"]][1]},
                  "subCategory": {"id": s["sub"], "name": SUB_NAME[s["sub"]]}} for s in SKU.values()],
    }
    projects, estimations, boqs, packages, events, sap = [], {}, {}, {}, {}, {}

    for project in PROJECTS:
        pid, floors = project["id"], project["floors"]
        headcount = sum(hc for _, hc in floors)
        published_lines = lines_for(project, 1.0)
        gsv = sum(l["gsv"] for l in published_lines)
        cogs = sum(l["cogs"] for l in published_lines)
        projects.append({
            "id": pid, "name": project["name"], "location": project["location"],
            "projectStudio": project["studio"], "country": "India", "currencyCode": "INR",
            "estimationType": "DETAILED", "stage": project["stage"], "status": project["stage"],
            "carpetArea": project["area"], "areaUnit": "sq ft", "wbsCode": project["wbs"],
            "publishedEstimationRevisionId": project["published"],
            "projectGSV": gsv, "projectCOGS": cogs, "projectNSV": gsv - cogs,
            "createdAt": project["created"], "updatedAt": project["updated"],
            "projectDetails": {"id": "d" + pid[1:], "totalHeadCount": headcount,
                               "headCountFromClient": headcount, "totalFloors": len(floors),
                               "totalProposedFloors": len(floors), "floorNames": [name for name, _ in floors],
                               "workingType": project["working"], "builtUpArea": int(project["area"] * 1.18)},
        })

        revisions, summaries = [], {}
        for rid, name, status, factor, author, created in project["revisions"]:
            lines = lines_for(project, factor)
            revisions.append({"id": rid, "name": name, "status": status, "revisionType": "ESTIMATION",
                              "counter": int(name[1:]), "discount": 0, "freeze": status in ("APPROVED", "ARCHIVED"),
                              "submittedToClient": status == "APPROVED", "createdAt": created, "updatedAt": created,
                              "createdUser": {"name": author}, "lastUpdatedUser": {"name": author}})
            by_floor = []
            for index, (floor, _) in enumerate(floors, start=1):
                floor_lines = [l for l in lines if l["floorIndex"] == index]
                by_floor.append({"floor": floor, "floorIdentifier": floor, "floorIndex": index,
                                 "summary": {"status": "ACTIVE",
                                             "parts": parts(floor_lines, lambda l: SUB_CATEGORY[l["sub"]][1])}})
            selection: dict[str, list[dict]] = defaultdict(list)
            for line in lines:
                selection[line["sub"]].append({**estimate_line(line), "itemCategoryId": line["room"],
                                               "floor": line["floor"]})
            rooms = []
            for index, (floor, hc) in enumerate(floors, start=1):
                meeting, cabins = whole(hc / 40), whole(hc / 60)
                prefix = "" if index == 1 else f"floor{index}__"
                rooms.append({"itemCategoryId": prefix + "open-office", "details": [
                    {"roomType": "Linear workstation 1200", "roomCount": whole(hc * 0.85 * factor),
                     "quantity": whole(hc * 0.85 * factor)},
                    {"roomType": "Height-adjustable desk", "roomCount": whole(hc * 0.15 * factor),
                     "quantity": whole(hc * 0.15 * factor)}]})
                rooms.append({"itemCategoryId": prefix + "meeting-rooms", "details": [
                    {"roomType": "8-seater meeting room", "roomCount": meeting, "quantity": meeting * 8}]})
                rooms.append({"itemCategoryId": prefix + "cabins", "details": [
                    {"roomType": "Manager cabin", "roomCount": cabins, "quantity": cabins}]})
            density = round(project["area"] / headcount)
            summaries[rid] = {
                "category": {"status": "ACTIVE", "parts": parts(lines, lambda l: SUB_CATEGORY[l["sub"]][1])},
                "room": {"status": "ACTIVE", "parts": parts(lines, lambda l: l["room"])},
                "floor": by_floor,
                "catalogSelection": selection,
                "roomHeadcount": rooms,
                "inputs": [
                    {"categoryName": "General", "updatedAt": created,
                     "data": {"workingType": project["working"], "carpetAreaSqFt": project["area"],
                              "densitySqFtPerPerson": density, "floors": len(floors)}},
                    {"categoryName": "Workspace", "updatedAt": created,
                     "data": {"workstationSize": "1200 x 600", "heightAdjustableShare": "15%",
                              "seatsPerMeetingRoom": 8, "peoplePerMeetingRoom": 40}},
                    {"categoryName": "MEP", "updatedAt": created,
                     "data": {"lightingLux": 350, "airConditioning": "VRF", "upsBackupMinutes": 30,
                              "sprinklerCoverage": "Full floor plate"}},
                    {"categoryName": "IT", "updatedAt": created,
                     "data": {"dataPointsPerSeat": 2, "cabling": "Cat 6A", "wifi": "Full coverage"}},
                ],
            }
        estimations[pid] = {"revisions": revisions, "summaries": summaries}

        if project["stage"] in ("ESTIMATION",):
            continue

        # ── BOQ: the published estimate, one aggregate per SKU ──────────────────────────
        plan = PACKAGE_PLAN.get(pid, {})
        by_sku: dict[str, list[dict]] = defaultdict(list)
        for line in published_lines:
            by_sku[line["sku"]].append(line)
        aggregates = []
        for code, rows in by_sku.items():
            sku = SKU[code]
            quantity = sum(l["totalQuantity"] for l in rows)
            amount = sum(l["gsv"] for l in rows)
            packaged = sku["sub"] in plan and plan[sku["sub"]] != "REJECTED"
            aggregates.append({"itemId": code, "itemName": sku["name"], "itemCategoryId": SUB_NAME[sku["sub"]],
                               "materialSubCategoryId": sku["sub"], "skuCount": 1, "totalQuantity": quantity,
                               "totalAmount": amount, "remainingQuantity": 0 if packaged else quantity,
                               "remainingAmount": 0 if packaged else amount,
                               "cogsAmount": sum(l["cogs"] for l in rows), "freezeGsvAmount": amount})
        boqs[pid] = {
            "summary": {"id": "b" + pid[1:], "status": "ACTIVE", "revisionNumber": 1, "floorTracked": len(floors) > 1,
                        "variationEnabled": project["stage"] in ("PR", "COMPLETED"),
                        "estimateId": project["published"], "createdAt": project["revisions"][-1][5],
                        "updatedAt": project["updated"], "subCategoryIds": list(SUB_NAME),
                        "floors": [{"floorIndex": i, "floor": name, "floorIdentifier": name, "name": name}
                                   for i, (name, _) in enumerate(floors, start=1)]},
            "totalGsv": gsv, "aggregates": aggregates,
        }

        # ── Packages and purchase requisitions ──────────────────────────────────────────
        rows_out, number = [], 0
        for sub, fate in plan.items():
            number += 1
            vendor_id, vendor, city, achieved = VENDORS[sub]
            sub_lines = [l for l in published_lines if l["sub"] == sub]
            items = []
            for code in dict.fromkeys(l["sku"] for l in sub_lines):
                sku, lines = SKU[code], [l for l in sub_lines if l["sku"] == code]
                total_quantity = sum(l["totalQuantity"] for l in lines)
                cost = round(sku["cogs"] * achieved)
                items.append({"quantity": sum(l["quantity"] for l in lines),
                              "bufferQuantity": sum(l["bufferQuantity"] for l in lines),
                              "totalQuantity": total_quantity, "gsv": sku["gsv"], "cogsPrice": cost,
                              "total": total_quantity * sku["gsv"], "totalCogs": total_quantity * cost,
                              "qsCogs": total_quantity * sku["cogs"],
                              "itemDetail": {"skuId": code, "sku": {"code": code, "name": sku["name"]}}})
            total, total_cogs = sum(i["total"] for i in items), sum(i["totalCogs"] for i in items)
            qs_cogs = sum(i["qsCogs"] for i in items)
            serial = f"{pid[1:]}{number:02d}"
            has_vendor = fate in ("PR+PO", "PR", "FINANCE", "CLOSED")
            record = {"id": "k" + serial, "name": f"{SUB_NAME[sub]} Package", "status": STATUS[fate],
                      "type": "MATERIAL", "prType": "STANDARD" if has_vendor else None, "subCategoryId": sub,
                      "category": f"{SUB_CATEGORY[sub][1]} / {SUB_NAME[sub]}",
                      "total": total, "totalCogs": total_cogs, "totalNsv": total - total_cogs, "qsCogs": qs_cogs,
                      "sapPurchaseRequest": "10" + serial + "0" if has_vendor else None,
                      "sapPONumber": "45" + serial + "00" if fate in ("PR+PO", "CLOSED") else None,
                      "prCreatedAt": project["updated"] if has_vendor else None,
                      "createdAt": project["revisions"][-1][5], "updatedAt": project["updated"],
                      "vendor": {"id": vendor_id, "name": vendor, "city": city} if has_vendor else None,
                      "remarks": "Returned to the buyer: quantities to be re-confirmed against the fire "
                                 "consultant's drawing." if fate == "REJECTED" else None,
                      "items": items}
            if record["sapPONumber"]:
                record["poDetails"] = {"poNumber": record["sapPONumber"], "poDate": project["updated"][:10],
                                       "poValue": total_cogs, "currency": "INR", "paymentTerms": "45 days",
                                       "deliveryStatus": "DELIVERED" if fate == "CLOSED" else "IN_PROGRESS"}
            rows_out.append({k: v for k, v in record.items() if v is not None})
        packages[pid] = rows_out

        # ── Sourcing events ────────────────────────────────────────────────────────────
        project_events = []
        for index, sub in enumerate([s for s in plan if s in ALTERNATE_BIDDERS], start=1):
            package = next(p for p in rows_out if p["subCategoryId"] == sub)
            awarded = package["status"] in ("PR", "FINANCE_APPROVAL_PENDING", "CLOSED")
            vendor_id, vendor, _, _ = VENDORS[sub]
            bidders = [(vendor_id, vendor, 1.0), *[(i, n, 1.04 + 0.03 * k)
                                                   for k, (i, n) in enumerate(ALTERNATE_BIDDERS[sub])]]
            responded = bidders if awarded else bidders[:2]
            project_events.append({
                "id": f"e{pid[1:]}{index}", "name": f"{SUB_NAME[sub]} RFQ", "status": "AWARDED" if awarded else "LIVE",
                "startDate": project["revisions"][-1][5][:10], "endDate": project["updated"][:10],
                "sealedBid": sub in ("sub202", "sub301"), "totalVendors": len(bidders),
                "totalResponse": len(responded), "currentRevision": 1, "createdAt": project["revisions"][-1][5],
                "eventVendors": [
                    {"vendorId": i, "vendor": {"name": n},
                     "status": ("AWARDED" if awarded and k == 0 else "SUBMITTED") if (i, n, f) in responded else "INVITED",
                     **({"submittedAt": project["updated"], "total": round(package["totalCogs"] * f)}
                        if (i, n, f) in responded else {})}
                    for k, (i, n, f) in enumerate(bidders)],
                "eventPackages": [{k: package[k] for k in ("id", "name", "status", "total", "totalCogs")}],
            })
        events[pid] = project_events

        sap[pid] = {"syncErrors": [], "variations": []}
    sap["p101"]["syncErrors"] = [
        {"skuCode": "HV-VRF-10HP", "message": "Material is not extended to the receiving plant.",
         "occurredAt": "2026-06-17T08:12:00Z"},
        {"skuCode": "SG-LKR-4T", "message": "Purchasing group is missing on the material record.",
         "occurredAt": "2026-06-17T08:12:00Z"}]
    sap["p105"]["variations"] = [
        {"variationNumber": "CO-01", "description": "Additional consulting room partitions",
         "status": "SYNCED", "amount": 412000, "syncedAt": "2026-01-14T10:00:00Z"}]
    return {"catalogue": catalogue, "projects": projects, "estimations": estimations, "boq": boqs,
            "packages": packages, "events": events, "sap": sap}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for name, content in build().items():
        (OUT / f"{name}.json").write_text(json.dumps(content, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"wrote {name}.json")


if __name__ == "__main__":
    main()

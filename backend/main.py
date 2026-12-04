from pathlib import Path
import os
import json
import urllib.parse
import urllib.request
import urllib.error
import re
import sqlite3
import secrets
from contextlib import contextmanager

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import FileResponse, PlainTextResponse
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parents[1]
DB_PATH = Path(__import__("os").environ.get("DATABASE_PATH", str(ROOT / "data" / "homes.db")))
DB_PATH.parent.mkdir(parents=True, exist_ok=True)

app = FastAPI(
    title="خانه‌یاب هوشمند",
    version="1.0.0",
    description="سامانه مستقل ثبت و جست‌وجوی آگهی مسکن در ایران",
)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["GET", "POST"], allow_headers=["*"])
app.add_middleware(GZipMiddleware, minimum_size=500)

@contextmanager
def db():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()

def init_db():
    with db() as conn:
        conn.execute("""
        CREATE TABLE IF NOT EXISTS listings (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            title TEXT NOT NULL, city TEXT NOT NULL, district TEXT NOT NULL,
            price INTEGER NOT NULL, area INTEGER NOT NULL, rooms INTEGER NOT NULL,
            property_type TEXT NOT NULL, description TEXT NOT NULL DEFAULT '',
            phone TEXT NOT NULL, owner_key TEXT, created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
        )""")
        columns = {row[1] for row in conn.execute("PRAGMA table_info(listings)").fetchall()}
        if "owner_key" not in columns:
            conn.execute("ALTER TABLE listings ADD COLUMN owner_key TEXT")
        conn.execute("""
        CREATE TABLE IF NOT EXISTS conversations (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            listing_id INTEGER NOT NULL,
            buyer_name TEXT NOT NULL,
            buyer_key TEXT NOT NULL UNIQUE,
            created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY(listing_id) REFERENCES listings(id)
        )""")
        conn.execute("""
        CREATE TABLE IF NOT EXISTS messages (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            conversation_id INTEGER NOT NULL,
            sender TEXT NOT NULL,
            body TEXT NOT NULL,
            created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY(conversation_id) REFERENCES conversations(id)
        )""")
init_db()

class ListingIn(BaseModel):
    title: str = Field(min_length=5, max_length=120)
    city: str = Field(min_length=2, max_length=60)
    district: str = Field(min_length=2, max_length=80)
    price: int = Field(gt=0, le=10**15, description="قیمت کل به تومان")
    area: int = Field(gt=0, le=10000)
    rooms: int = Field(ge=0, le=20)
    property_type: str = Field(default="آپارتمان", max_length=40)
    description: str = Field(default="", max_length=2000)
    phone: str = Field(min_length=8, max_length=20)

def normalize(s: str) -> str:
    table = str.maketrans("۰۱۲۳۴۵۶۷۸۹٠١٢٣٤٥٦٧٨٩", "01234567890123456789")
    return s.translate(table).replace("ي", "ی").replace("ك", "ک").replace("٬", "").replace(",", "")

def parse_request(q: str):
    s = normalize(q).lower()
    criteria = {}
    city_patterns = ["تهران","کرج","مشهد","اصفهان","شیراز","تبریز","قم","رشت","اهواز","یزد","کرمان","ارومیه","قزوین","ساری","گرگان","بندرعباس","کیش"]
    for city in city_patterns:
        if city in s:
            criteria["city"] = city
            break
    number = r"(\d+(?:\.\d+)?)"
    budget = re.search(r"(?:تا|حداکثر|بودجه|زیر)\s*" + number + r"\s*(میلیارد|میلیون)?", s)
    if budget:
        n = float(budget.group(1)); unit = budget.group(2) or ""
        criteria["max_price"] = int(n * (1_000_000_000 if "میلیارد" in unit else 1_000_000 if "میلیون" in unit else 1))
    area = re.search(r"(?:" + number + r")\s*(?:تا\s*" + number + r"\s*)?متر", s)
    if area:
        criteria["min_area"] = int(float(area.group(1)))
        if area.group(2): criteria["max_area"] = int(float(area.group(2)))
        else: criteria["max_area"] = int(float(area.group(1)))
    rooms = re.search(r"(\d+)\s*خواب", s)
    if rooms: criteria["rooms"] = int(rooms.group(1))
    districts = ["صادقیه","پونک","جنت‌آباد","تهرانپارس","سعادت‌آباد","نارمک","پیروزی","ونک","زعفرانیه","گوهردشت","عظیمیه","گلسار"]
    for district in districts:
        if district in s:
            criteria["district"] = district
            break
    return criteria

@app.get("/robots.txt", response_class=PlainTextResponse)
def robots():
    return "User-agent: *\nAllow: /\nDisallow: /api/\nSitemap: https://homevalueai-international.onrender.com/sitemap.xml\n"

@app.get("/sitemap.xml")
def sitemap():
    xml = """<?xml version="1.0" encoding="UTF-8"?>
<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">
  <url><loc>https://homevalueai-international.onrender.com/</loc><changefreq>weekly</changefreq><priority>1.0</priority></url>
</urlset>"""
    from fastapi.responses import Response
    return Response(content=xml, media_type="application/xml")

@app.get("/api/health")
def health():
    return {"status": "ok", "service": "خانه‌یاب هوشمند"}

@app.get("/api/listings")
def search_listings(q: str = Query(default="", max_length=500), city: str = "", district: str = "",
                    max_price: int | None = None, min_area: int | None = None,
                    max_area: int | None = None, rooms: int | None = None):
    parsed = parse_request(q)
    city = city or parsed.get("city", "")
    district = district or parsed.get("district", "")
    max_price = max_price or parsed.get("max_price")
    min_area = min_area or parsed.get("min_area")
    max_area = max_area or parsed.get("max_area")
    rooms = rooms if rooms is not None else parsed.get("rooms")
    clauses, values = [], []
    for field, value in [("city", city), ("district", district)]:
        if value:
            clauses.append(field + " LIKE ?"); values.append("%" + value + "%")
    if max_price: clauses.append("price <= ?"); values.append(max_price)
    if min_area: clauses.append("area >= ?"); values.append(min_area)
    if max_area: clauses.append("area <= ?"); values.append(max_area)
    if rooms is not None: clauses.append("rooms = ?"); values.append(rooms)
    sql = "SELECT * FROM listings" + (" WHERE " + " AND ".join(clauses) if clauses else "") + " ORDER BY created_at DESC LIMIT 100"
    with db() as conn:
        rows = [dict(row) for row in conn.execute(sql, values).fetchall()]
        for row in rows:
            row.pop("owner_key", None)
        total = conn.execute("SELECT COUNT(*) FROM listings" + (" WHERE " + " AND ".join(clauses) if clauses else ""), values).fetchone()[0]
    return {"criteria": {k:v for k,v in {"city":city,"district":district,"max_price":max_price,"min_area":min_area,"max_area":max_area,"rooms":rooms}.items() if v is not None and v != ""}, "total": total, "listings": rows}

@app.post("/api/listings", status_code=201)
def create_listing(payload: ListingIn):
    owner_key = secrets.token_urlsafe(32)
    with db() as conn:
        cur = conn.execute("""INSERT INTO listings(title,city,district,price,area,rooms,property_type,description,phone,owner_key)
        VALUES(?,?,?,?,?,?,?,?,?,?)""", (payload.title,payload.city,payload.district,payload.price,payload.area,payload.rooms,payload.property_type,payload.description,payload.phone,owner_key))
        row = dict(conn.execute("SELECT * FROM listings WHERE id=?", (cur.lastrowid,)).fetchone())
        row.pop("owner_key", None)
        row["owner_key"] = owner_key
        return row

class ConversationIn(BaseModel):
    listing_id: int = Field(gt=0)
    buyer_name: str = Field(min_length=2, max_length=80)
    message: str = Field(min_length=2, max_length=2000)

class MessageIn(BaseModel):
    access_key: str = Field(min_length=20, max_length=200)
    body: str = Field(min_length=1, max_length=2000)

@app.post("/api/conversations", status_code=201)
def create_conversation(payload: ConversationIn):
    buyer_key = secrets.token_urlsafe(32)
    with db() as conn:
        listing = conn.execute("SELECT id FROM listings WHERE id=?", (payload.listing_id,)).fetchone()
        if not listing:
            raise HTTPException(status_code=404, detail="آگهی پیدا نشد.")
        cur = conn.execute("INSERT INTO conversations(listing_id,buyer_name,buyer_key) VALUES(?,?,?)",
                           (payload.listing_id, payload.buyer_name.strip(), buyer_key))
        conn.execute("INSERT INTO messages(conversation_id,sender,body) VALUES(?,?,?)",
                     (cur.lastrowid, "buyer", payload.message.strip()))
        return {"conversation_id": cur.lastrowid, "access_key": buyer_key, "message": "گفت‌وگو ایجاد شد."}

@app.get("/api/inbox")
def seller_inbox(owner_key: str = Query(min_length=20, max_length=200)):
    with db() as conn:
        listing = conn.execute("SELECT id FROM listings WHERE owner_key=?", (owner_key,)).fetchone()
        if not listing:
            raise HTTPException(status_code=403, detail="کلید صندوق پیام معتبر نیست.")
        rows = conn.execute("""
            SELECT c.id,c.listing_id,c.buyer_name,c.created_at,
                   (SELECT body FROM messages m WHERE m.conversation_id=c.id ORDER BY m.id DESC LIMIT 1) AS last_message,
                   (SELECT created_at FROM messages m WHERE m.conversation_id=c.id ORDER BY m.id DESC LIMIT 1) AS last_at
            FROM conversations c WHERE c.listing_id=? ORDER BY c.id DESC
        """, (listing["id"],)).fetchall()
        return {"conversations": [dict(x) for x in rows]}

@app.get("/api/conversations/{conversation_id}")
def read_conversation(conversation_id: int, access_key: str = Query(min_length=20, max_length=200)):
    with db() as conn:
        row = conn.execute("""
            SELECT c.*,l.owner_key FROM conversations c JOIN listings l ON l.id=c.listing_id WHERE c.id=?
        """, (conversation_id,)).fetchone()
        if not row or access_key not in (row["buyer_key"], row["owner_key"]):
            raise HTTPException(status_code=403, detail="دسترسی به این گفت‌وگو مجاز نیست.")
        messages = conn.execute("SELECT id,sender,body,created_at FROM messages WHERE conversation_id=? ORDER BY id", (conversation_id,)).fetchall()
        return {"conversation_id": conversation_id, "buyer_name": row["buyer_name"], "messages": [dict(x) for x in messages]}

@app.post("/api/conversations/{conversation_id}/messages", status_code=201)
def send_message(conversation_id: int, payload: MessageIn):
    with db() as conn:
        row = conn.execute("""
            SELECT c.buyer_key,l.owner_key FROM conversations c JOIN listings l ON l.id=c.listing_id WHERE c.id=?
        """, (conversation_id,)).fetchone()
        if not row:
            raise HTTPException(status_code=404, detail="گفت‌وگو پیدا نشد.")
        if payload.access_key == row["buyer_key"]:
            sender = "buyer"
        elif payload.access_key == row["owner_key"]:
            sender = "seller"
        else:
            raise HTTPException(status_code=403, detail="کلید دسترسی معتبر نیست.")
        cur = conn.execute("INSERT INTO messages(conversation_id,sender,body) VALUES(?,?,?)",
                           (conversation_id, sender, payload.body.strip()))
        return {"id": cur.lastrowid, "sender": sender, "body": payload.body.strip()}

@app.get("/favicon.svg")
def favicon():
    return FileResponse(ROOT / "frontend" / "favicon.svg", media_type="image/svg+xml")

@app.get("/")
def home():
    return FileResponse(ROOT / "frontend" / "index.html", headers={"Cache-Control": "public, max-age=120, stale-while-revalidate=300"})


EXTERNAL_SOURCES = [
    "divar.ir", "sheypoor.com", "kilid.com", "zoomila.com",
    "iranfile.ir", "melkradar.com"
]

@app.get("/api/discover")
def discover_properties(q: str = Query(default="", min_length=2, max_length=300)):
    """
    Search publicly indexed property listings through the Brave Search API.
    Requires BRAVE_SEARCH_API_KEY. Results link to their original publisher.
    """
    api_key = os.environ.get("BRAVE_SEARCH_API_KEY", "").strip()
    query = normalize(q).strip()
    if len(query) < 2:
        raise HTTPException(status_code=422, detail="عبارت جست‌وجو را دقیق‌تر وارد کن.")
    if not api_key:
        links = [
            {"title": "جست‌وجو در دیوار", "source": "divar.ir"},
            {"title": "جست‌وجو در شیپور", "source": "sheypoor.com"},
            {"title": "جست‌وجو در کیلید", "source": "kilid.com"},
            {"title": "جست‌وجو در زومیلا", "source": "zoomila.com"},
            {"title": "جست‌وجو در ایران‌فایل", "source": "iranfile.ir"},
            {"title": "جست‌وجو در ملک‌رادار", "source": "melkradar.com"},
        ]
        for item in links:
            item["url"] = "https://www.google.com/search?" + urllib.parse.urlencode({"q": f"site:{item['source']} {query}"})
        return {
            "query": query, "provider": "Google public web search links",
            "mode": "source_links", "total": len(links), "results": links,
            "notice": "برای مشاهدهٔ آگهی‌های هر منبع، لینک آن را باز کن. دریافت و نمایش خودکار نتایج داخل خانه‌یاب به کلید API جست‌وجو نیاز دارد."
        }
    domain_query = " OR ".join("site:" + domain for domain in EXTERNAL_SOURCES)
    search_text = f"( {domain_query} ) ملک خانه آپارتمان {query}"
    params = urllib.parse.urlencode({"q": search_text, "count": 20, "country": "IR", "search_lang": "fa"})
    request = urllib.request.Request(
        "https://api.search.brave.com/res/v1/web/search?" + params,
        headers={"Accept": "application/json", "X-Subscription-Token": api_key, "User-Agent": "KhanehYab/1.0"}
    )
    try:
        with urllib.request.urlopen(request, timeout=15) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        if exc.code in (401, 403):
            raise HTTPException(status_code=502, detail="کلید سرویس جست‌وجوی بیرونی معتبر نیست یا دسترسی آن کافی نیست.")
        raise HTTPException(status_code=502, detail="سرویس جست‌وجوی بیرونی موقتاً پاسخ‌گو نیست.")
    except Exception:
        raise HTTPException(status_code=502, detail="ارتباط با سرویس جست‌وجوی بیرونی برقرار نشد.")
    results = []
    seen = set()
    for item in payload.get("web", {}).get("results", []):
        url = item.get("url", "")
        if not url.startswith("https://") or url in seen:
            continue
        seen.add(url)
        host = urllib.parse.urlparse(url).netloc.lower().removeprefix("www.")
        if not any(host == d or host.endswith("." + d) for d in EXTERNAL_SOURCES):
            continue
        results.append({
            "title": item.get("title", "آگهی ملک"),
            "url": url,
            "description": item.get("description", ""),
            "source": host,
            "source_type": "web_index"
        })
    return {
        "query": query,
        "provider": "Brave Search",
        "total": len(results),
        "results": results,
        "notice": "نتایج از صفحات عمومیِ نمایه‌شده به دست آمده‌اند؛ قیمت و موجودی را در منبع اصلی بررسی کن."
    }

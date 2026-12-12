import json
import sqlite3
from collections import Counter, defaultdict
from datetime import datetime
from typing import Any, Dict, List, Optional

from app.config import DATA_DIR, PURE_THRESHOLD

DB_PATH = DATA_DIR / "history.db"

SCAN_EXTRA_COLUMNS = [
    ("inspector", "TEXT DEFAULT 'admin'"),
    ("audit_status", "TEXT DEFAULT 'Pending'"),
    ("audit_note", "TEXT DEFAULT ''"),
    ("audited_by", "TEXT DEFAULT ''"),
    ("audited_at", "TEXT DEFAULT ''"),
    ("audited_breakdown_json", "TEXT DEFAULT ''"),
    ("audited_dominant_variety", "TEXT DEFAULT ''"),
    ("audited_dominant_percentage", "REAL DEFAULT 0.0"),
    ("audited_status", "TEXT DEFAULT ''"),
    ("metrics_json", "TEXT DEFAULT '{}'"),
    ("audit_trail_json", "TEXT DEFAULT '[]'"),
    ("dataset_split", "TEXT DEFAULT 'train'"),
    ("created_iso", "TEXT DEFAULT ''"),
]


def _connect() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    with _connect() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS scans (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                run_id TEXT NOT NULL,
                filename TEXT NOT NULL,
                image_url TEXT NOT NULL,
                product_name TEXT DEFAULT '',
                variety_name TEXT DEFAULT '',
                batch_no TEXT DEFAULT '',
                order_no TEXT DEFAULT '',
                status TEXT NOT NULL,
                total_grains INTEGER NOT NULL,
                dominant_variety TEXT NOT NULL,
                dominant_percentage REAL NOT NULL,
                breakdown_json TEXT NOT NULL,
                grains_json TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
        """)

        # Auto-migrate existing scans table safely
        existing_cols = {
            row["name"] for row in conn.execute("PRAGMA table_info(scans)").fetchall()
        }
        for col_name, col_def in SCAN_EXTRA_COLUMNS:
            if col_name not in existing_cols:
                conn.execute(f"ALTER TABLE scans ADD COLUMN {col_name} {col_def}")

        # Backfill created_iso for any legacy rows
        today_iso = datetime.now().strftime("%Y-%m-%d")
        conn.execute(
            "UPDATE scans SET created_iso = ? WHERE created_iso IS NULL OR created_iso = ''",
            (today_iso,),
        )

        # Custom supervisor-added rice classes
        conn.execute("""
            CREATE TABLE IF NOT EXISTS custom_classes (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT UNIQUE NOT NULL,
                created_at TEXT NOT NULL
            )
        """)

        # RBAC Users table
        conn.execute("""
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT UNIQUE NOT NULL,
                full_name TEXT NOT NULL,
                role TEXT NOT NULL,
                department TEXT NOT NULL,
                status TEXT DEFAULT 'Active',
                created_at TEXT NOT NULL
            )
        """)

        # Buyer / Export Quality Spec Profiles
        conn.execute("""
            CREATE TABLE IF NOT EXISTS spec_profiles (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT UNIQUE NOT NULL,
                min_purity REAL NOT NULL,
                max_broken REAL NOT NULL,
                min_lw_ratio REAL NOT NULL,
                max_chalky REAL NOT NULL
            )
        """)

        # Model Training Runs Registry
        conn.execute("""
            CREATE TABLE IF NOT EXISTS training_runs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                run_name TEXT NOT NULL,
                base_model TEXT NOT NULL,
                status TEXT NOT NULL,
                progress INTEGER DEFAULT 0,
                date_range TEXT DEFAULT 'All time',
                train_count INTEGER DEFAULT 0,
                val_count INTEGER DEFAULT 0,
                test_count INTEGER DEFAULT 0,
                crop_count INTEGER DEFAULT 0,
                val_acc REAL DEFAULT 0.0,
                test_acc REAL DEFAULT 0.0,
                is_production INTEGER DEFAULT 0,
                export_dir TEXT DEFAULT '',
                actor TEXT DEFAULT 'admin',
                created_at TEXT NOT NULL
            )
        """)

        # Seed default users if empty
        if conn.execute("SELECT COUNT(*) FROM users").fetchone()[0] == 0:
            now_str = datetime.now().strftime("%d %b %Y")
            conn.executemany(
                "INSERT INTO users (username, full_name, role, department, status, created_at) VALUES (?, ?, ?, ?, 'Active', ?)",
                [
                    ("admin", "Dr. VCA Lab Lead", "Admin", "VCA Lab · IIT (BHU)", now_str),
                    ("supervisor", "Quality Assurance Lead", "Supervisor", "Grain Certification Unit", now_str),
                    ("inspector", "Lab Optical Operator", "Inspector", "Flatbed Scanner Station", now_str),
                ],
            )

        # Seed default export/buyer spec profiles if empty
        if conn.execute("SELECT COUNT(*) FROM spec_profiles").fetchone()[0] == 0:
            conn.executemany(
                "INSERT INTO spec_profiles (name, min_purity, max_broken, min_lw_ratio, max_chalky) VALUES (?, ?, ?, ?, ?)",
                [
                    ("APEDA Export Basmati", 95.0, 2.0, 3.6, 8.0),
                    ("Domestic Grade A", 90.0, 5.0, 2.8, 15.0),
                    ("Precision Lab Strict", 97.5, 1.0, 3.8, 5.0),
                ],
            )

        # Seed baseline production checkpoint if empty
        if conn.execute("SELECT COUNT(*) FROM training_runs").fetchone()[0] == 0:
            conn.execute(
                """
                INSERT INTO training_runs (
                    run_name, base_model, status, progress, date_range,
                    train_count, val_count, test_count, crop_count,
                    val_acc, test_acc, is_production, export_dir, actor, created_at
                ) VALUES (?, ?, 'Production', 100, 'Baseline Corpus', 180, 24, 24, 28450, 94.3, 93.8, 1, 'weights/best_convnext_oriented.pth', 'admin', ?)
                """,
                ("ConvNeXt-Tiny Baseline v1.0", "best_convnext_oriented.pth", "01 Dec 2026 10:00 AM"),
            )

        conn.commit()


def _assign_dataset_split(conn: sqlite3.Connection) -> str:
    total = conn.execute("SELECT COUNT(*) FROM scans").fetchone()[0]
    mod = total % 10
    if mod == 9:
        return "test"  # Locked 10% hold-out evaluation set
    if mod == 8:
        return "val"
    return "train"


def save_scan(data: Dict[str, Any]) -> int:
    now = datetime.now()
    created_at = now.strftime("%d %b %Y %I:%M %p")
    created_iso = now.strftime("%Y-%m-%d")
    inspector = data.get("inspector") or "admin"
    trail = [{
        "action": "Scan saved",
        "actor": inspector,
        "timestamp": created_at,
        "note": f"Batch {data.get('batch_no') or 'N/A'} logged for review",
    }]

    with _connect() as conn:
        split = _assign_dataset_split(conn)
        cur = conn.execute(
            """
            INSERT INTO scans (
                run_id, filename, image_url, inspector, product_name, variety_name,
                batch_no, order_no, status, total_grains, dominant_variety,
                dominant_percentage, breakdown_json, grains_json, metrics_json,
                audit_status, audit_trail_json, dataset_split, created_at, created_iso
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'Pending', ?, ?, ?, ?)
            """,
            (
                data["run_id"],
                data["filename"],
                data["image_url"],
                inspector,
                data.get("product_name", ""),
                data.get("variety_name", ""),
                data.get("batch_no", ""),
                data.get("order_no", ""),
                data["status"],
                data["total_grains"],
                data["dominant_variety"],
                data["dominant_percentage"],
                json.dumps(data["breakdown"]),
                json.dumps(data["grains"]),
                json.dumps(data.get("metrics", {})),
                json.dumps(trail),
                split,
                created_at,
                created_iso,
            ),
        )
        conn.commit()
        return cur.lastrowid


def _safe_json(val: Optional[str], fallback: Any) -> Any:
    if not val:
        return fallback
    try:
        return json.loads(val)
    except Exception:
        return fallback


def _row_to_dict(row: sqlite3.Row, include_grains: bool = True) -> Dict[str, Any]:
    breakdown = _safe_json(row["breakdown_json"], [])
    audited_breakdown = _safe_json(row["audited_breakdown_json"], [])
    metrics = _safe_json(row["metrics_json"], {})
    audit_trail = _safe_json(row["audit_trail_json"], [])

    item = {
        "id": row["id"],
        "run_id": row["run_id"],
        "filename": row["filename"],
        "image_url": row["image_url"],
        "inspector": row["inspector"] or "admin",
        "product_name": row["product_name"] or "",
        "variety_name": row["variety_name"] or "",
        "batch_no": row["batch_no"] or "",
        "order_no": row["order_no"] or "",
        "status": row["status"],
        "total_grains": row["total_grains"],
        "dominant_variety": row["dominant_variety"],
        "dominant_percentage": row["dominant_percentage"],
        "breakdown": breakdown,
        "metrics": metrics,
        "audit_status": row["audit_status"] or "Pending",
        "audit_note": row["audit_note"] or "",
        "audited_by": row["audited_by"] or "",
        "audited_at": row["audited_at"] or "",
        "audited_breakdown": audited_breakdown,
        "audited_dominant_variety": row["audited_dominant_variety"] or "",
        "audited_dominant_percentage": row["audited_dominant_percentage"] or 0.0,
        "audited_status": row["audited_status"] or "",
        "audit_trail": audit_trail,
        "dataset_split": row["dataset_split"] or "train",
        "created_at": row["created_at"],
        "created_iso": row["created_iso"] or "",
    }
    if include_grains:
        item["grains"] = _safe_json(row["grains_json"], [])
    return item


def list_scans(
    search: Optional[str] = None,
    audit_status: Optional[str] = None,
    date_from: Optional[str] = None,
    date_to: Optional[str] = None,
    include_grains: bool = False,
) -> List[Dict[str, Any]]:
    query = "SELECT * FROM scans WHERE 1=1"
    params: List[Any] = []

    if audit_status and audit_status.lower() != "all":
        query += " AND LOWER(audit_status) = LOWER(?)"
        params.append(audit_status)

    if date_from:
        query += " AND created_iso >= ?"
        params.append(date_from)

    if date_to:
        query += " AND created_iso <= ?"
        params.append(date_to)

    if search:
        like = f"%{search.strip()}%"
        query += (
            " AND (product_name LIKE ? OR variety_name LIKE ? OR batch_no LIKE ?"
            " OR order_no LIKE ? OR dominant_variety LIKE ? OR inspector LIKE ?)"
        )
        params.extend([like] * 6)

    query += " ORDER BY id DESC"

    with _connect() as conn:
        rows = conn.execute(query, params).fetchall()
        return [_row_to_dict(r, include_grains=include_grains) for r in rows]


def get_scan(scan_id: int) -> Optional[Dict[str, Any]]:
    with _connect() as conn:
        row = conn.execute("SELECT * FROM scans WHERE id = ?", (scan_id,)).fetchone()
        return _row_to_dict(row, include_grains=True) if row else None


def delete_scan(scan_id: int) -> bool:
    with _connect() as conn:
        cur = conn.execute("DELETE FROM scans WHERE id = ?", (scan_id,))
        conn.commit()
        return cur.rowcount > 0


def apply_audit_action(scan_id: int, payload: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    scan = get_scan(scan_id)
    if not scan:
        return None

    action = payload["action"].lower()
    actor = payload.get("actor") or "supervisor"
    note = (payload.get("note") or "").strip()
    now_str = datetime.now().strftime("%d %b %Y %I:%M %p")
    grains = scan["grains"]
    trail = list(scan["audit_trail"])

    # Apply per-grain patches if supplied
    patches = payload.get("grains")
    changed_count = 0
    excluded_count = 0
    if patches:
        patch_map = {p["grain_id"]: p for p in patches}
        for g in grains:
            p = patch_map.get(g["grain_id"])
            if p is not None:
                g["audited_class"] = p.get("audited_class")
                g["excluded"] = bool(p.get("excluded", False))
                g["changed"] = bool(p.get("changed", False))
            if g.get("changed"):
                changed_count += 1
            if g.get("excluded"):
                excluded_count += 1
    else:
        changed_count = sum(1 for g in grains if g.get("changed"))
        excluded_count = sum(1 for g in grains if g.get("excluded"))

    # Recompute audited variety breakdown over non-excluded grains
    active_grains = [g for g in grains if not g.get("excluded")]
    counts = Counter()
    for g in active_grains:
        effective_cls = g.get("audited_class") or g["predicted_class"]
        counts[effective_cls] += 1

    active_total = len(active_grains)
    if active_total > 0:
        audited_breakdown = [
            {"variety": v, "count": c, "percentage": round((c / active_total) * 100.0, 1)}
            for v, c in counts.most_common()
        ]
        aud_dom_var = audited_breakdown[0]["variety"]
        aud_dom_pct = audited_breakdown[0]["percentage"]
        aud_purity = "PURE" if aud_dom_pct >= PURE_THRESHOLD else "BLENDED"
    else:
        audited_breakdown = []
        aud_dom_var = "None"
        aud_dom_pct = 0.0
        aud_purity = "NO_GRAINS"

    if action == "approve":
        new_audit_status = "Verified"
        trail.append({
            "action": "Approved AI prediction",
            "actor": actor,
            "timestamp": now_str,
            "note": note or "Prediction verified without changes",
        })
    elif action == "reject":
        new_audit_status = "Rejected"
        trail.append({
            "action": "Rejected scan",
            "actor": actor,
            "timestamp": now_str,
            "note": note or "Rejected during supervisor audit",
        })
    else:
        new_audit_status = "Corrected" if (changed_count > 0 or excluded_count > 0) else "Verified"
        trail.append({
            "action": f"Saved audit ({changed_count} relabeled, {excluded_count} excluded)",
            "actor": actor,
            "timestamp": now_str,
            "note": note or f"Final dominant: {aud_dom_var} ({aud_dom_pct}%)",
        })

    with _connect() as conn:
        conn.execute(
            """
            UPDATE scans
            SET grains_json = ?,
                audit_status = ?,
                audit_note = ?,
                audited_by = ?,
                audited_at = ?,
                audited_breakdown_json = ?,
                audited_dominant_variety = ?,
                audited_dominant_percentage = ?,
                audited_status = ?,
                audit_trail_json = ?
            WHERE id = ?
            """,
            (
                json.dumps(grains),
                new_audit_status,
                note,
                actor,
                now_str,
                json.dumps(audited_breakdown),
                aud_dom_var,
                aud_dom_pct,
                aud_purity,
                json.dumps(trail),
                scan_id,
            ),
        )
        conn.commit()

    return get_scan(scan_id)


def get_custom_classes() -> List[str]:
    with _connect() as conn:
        rows = conn.execute("SELECT name FROM custom_classes ORDER BY name ASC").fetchall()
        return [r["name"] for r in rows]


def add_custom_class(name: str) -> str:
    clean = name.strip()
    now_str = datetime.now().strftime("%d %b %Y %I:%M %p")
    with _connect() as conn:
        conn.execute(
            "INSERT OR IGNORE INTO custom_classes (name, created_at) VALUES (?, ?)",
            (clean, now_str),
        )
        conn.commit()
    return clean


def get_analytics() -> Dict[str, Any]:
    scans = list_scans(include_grains=False)
    total_scans = len(scans)
    total_grains = sum(s["total_grains"] for s in scans)

    variety_grain_counts = Counter()
    variety_scan_counts = Counter()
    admixture_counts = Counter()
    day_buckets: Dict[str, Dict[str, Any]] = defaultdict(lambda: {"count": 0, "purity_sum": 0.0})

    pure_count = 0
    blended_count = 0
    pending_audits = 0
    verified_audits = 0
    corrected_audits = 0
    rejected_audits = 0
    broken_vals: List[float] = []
    conf_vals: List[float] = []
    purity_trend: List[Dict[str, Any]] = []

    for s in reversed(scans):  # Chronological order for trend charts
        eff_status = s["audited_status"] or s["status"]
        eff_dom = s["audited_dominant_variety"] or s["dominant_variety"]
        eff_pct = s["audited_dominant_percentage"] or s["dominant_percentage"]
        eff_breakdown = s["audited_breakdown"] or s["breakdown"]

        if eff_status == "PURE":
            pure_count += 1
        elif eff_status == "BLENDED":
            blended_count += 1

        ast = (s["audit_status"] or "Pending").lower()
        if ast == "pending":
            pending_audits += 1
        elif ast == "verified":
            verified_audits += 1
        elif ast == "corrected":
            corrected_audits += 1
        elif ast == "rejected":
            rejected_audits += 1

        variety_scan_counts[eff_dom] += 1
        for row in eff_breakdown:
            variety_grain_counts[row["variety"]] += row["count"]
            if row["variety"] != eff_dom and row["count"] > 0:
                admixture_counts[f"{eff_dom} ← {row['variety']}"] += row["count"]

        metrics = s.get("metrics") or {}
        if "broken_percentage" in metrics:
            broken_vals.append(float(metrics["broken_percentage"]))
        if "avg_confidence" in metrics:
            conf_vals.append(float(metrics["avg_confidence"]))

        iso = s.get("created_iso") or datetime.now().strftime("%Y-%m-%d")
        day_buckets[iso]["count"] += 1
        day_buckets[iso]["purity_sum"] += float(eff_pct)

        purity_trend.append({
            "scan_id": s["id"],
            "label": f"#{s['id']} {eff_dom}",
            "purity": round(float(eff_pct), 1),
            "broken": round(float(metrics.get("broken_percentage", 0.0)), 1),
            "date": s["created_at"],
        })

    scans_per_day = []
    for iso in sorted(day_buckets.keys()):
        b = day_buckets[iso]
        try:
            lbl = datetime.strptime(iso, "%Y-%m-%d").strftime("%d %b")
        except Exception:
            lbl = iso
        scans_per_day.append({
            "date": iso,
            "label": lbl,
            "count": b["count"],
            "avg_purity": round(b["purity_sum"] / max(b["count"], 1), 1),
        })

    variety_distribution = [
        {
            "variety": v,
            "grains": c,
            "scans": variety_scan_counts.get(v, 0),
        }
        for v, c in variety_grain_counts.most_common(12)
    ]

    admixture_pairs = [
        {"pair": pair, "grains": cnt}
        for pair, cnt in admixture_counts.most_common(8)
    ]

    avg_purity = round(
        sum((s["audited_dominant_percentage"] or s["dominant_percentage"]) for s in scans) / total_scans, 1
    ) if total_scans else 0.0

    return {
        "total_scans": total_scans,
        "total_grains": total_grains,
        "varieties_detected": len(variety_grain_counts),
        "pure_count": pure_count,
        "blended_count": blended_count,
        "pending_audits": pending_audits,
        "verified_audits": verified_audits,
        "corrected_audits": corrected_audits,
        "rejected_audits": rejected_audits,
        "avg_purity": avg_purity,
        "avg_broken_pct": round(sum(broken_vals) / len(broken_vals), 1) if broken_vals else 0.0,
        "avg_confidence": round(sum(conf_vals) / len(conf_vals), 1) if conf_vals else 0.0,
        "scans_per_day": scans_per_day,
        "purity_trend": purity_trend[-15:],
        "variety_distribution": variety_distribution,
        "admixture_pairs": admixture_pairs,
    }


def list_users() -> List[Dict[str, Any]]:
    with _connect() as conn:
        rows = conn.execute("SELECT * FROM users ORDER BY id ASC").fetchall()
        return [dict(r) for r in rows]


def create_user(data: Dict[str, Any]) -> Dict[str, Any]:
    now_str = datetime.now().strftime("%d %b %Y")
    with _connect() as conn:
        cur = conn.execute(
            "INSERT INTO users (username, full_name, role, department, status, created_at) VALUES (?, ?, ?, ?, 'Active', ?)",
            (data["username"].strip(), data["full_name"].strip(), data["role"], data["department"], now_str),
        )
        conn.commit()
        row = conn.execute("SELECT * FROM users WHERE id = ?", (cur.lastrowid,)).fetchone()
        return dict(row)


def delete_user(user_id: int) -> bool:
    with _connect() as conn:
        cur = conn.execute("DELETE FROM users WHERE id = ?", (user_id,))
        conn.commit()
        return cur.rowcount > 0


def list_spec_profiles() -> List[Dict[str, Any]]:
    with _connect() as conn:
        rows = conn.execute("SELECT * FROM spec_profiles ORDER BY id ASC").fetchall()
        return [dict(r) for r in rows]


def upsert_spec_profile(data: Dict[str, Any]) -> Dict[str, Any]:
    with _connect() as conn:
        conn.execute(
            """
            INSERT INTO spec_profiles (name, min_purity, max_broken, min_lw_ratio, max_chalky)
            VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(name) DO UPDATE SET
                min_purity = excluded.min_purity,
                max_broken = excluded.max_broken,
                min_lw_ratio = excluded.min_lw_ratio,
                max_chalky = excluded.max_chalky
            """,
            (data["name"].strip(), data["min_purity"], data["max_broken"], data["min_lw_ratio"], data["max_chalky"]),
        )
        conn.commit()
        row = conn.execute("SELECT * FROM spec_profiles WHERE name = ?", (data["name"].strip(),)).fetchone()
        return dict(row)


def delete_spec_profile(spec_id: int) -> bool:
    with _connect() as conn:
        cur = conn.execute("DELETE FROM spec_profiles WHERE id = ?", (spec_id,))
        conn.commit()
        return cur.rowcount > 0


def list_training_runs() -> List[Dict[str, Any]]:
    with _connect() as conn:
        rows = conn.execute("SELECT * FROM training_runs ORDER BY id DESC").fetchall()
        return [dict(r) for r in rows]


def get_training_run(run_id: int) -> Optional[Dict[str, Any]]:
    with _connect() as conn:
        row = conn.execute("SELECT * FROM training_runs WHERE id = ?", (run_id,)).fetchone()
        return dict(row) if row else None


def insert_training_run(data: Dict[str, Any]) -> int:
    now_str = datetime.now().strftime("%d %b %Y %I:%M %p")
    with _connect() as conn:
        cur = conn.execute(
            """
            INSERT INTO training_runs (
                run_name, base_model, status, progress, date_range,
                train_count, val_count, test_count, crop_count,
                val_acc, test_acc, is_production, export_dir, actor, created_at
            ) VALUES (?, ?, 'Running', 10, ?, ?, ?, ?, ?, 0.0, 0.0, 0, ?, ?, ?)
            """,
            (
                data["run_name"],
                data["base_model"],
                data["date_range"],
                data["train_count"],
                data["val_count"],
                data["test_count"],
                data["crop_count"],
                data["export_dir"],
                data.get("actor", "admin"),
                now_str,
            ),
        )
        conn.commit()
        return cur.lastrowid


def update_training_run(run_id: int, **fields):
    if not fields:
        return
    cols = ", ".join(f"{k} = ?" for k in fields.keys())
    vals = list(fields.values()) + [run_id]
    with _connect() as conn:
        conn.execute(f"UPDATE training_runs SET {cols} WHERE id = ?", vals)
        conn.commit()


def promote_training_run(run_id: int) -> bool:
    with _connect() as conn:
        exists = conn.execute("SELECT id FROM training_runs WHERE id = ?", (run_id,)).fetchone()
        if not exists:
            return False
        conn.execute("UPDATE training_runs SET is_production = 0, status = 'Archived (N-1)' WHERE is_production = 1")
        conn.execute("UPDATE training_runs SET is_production = 1, status = 'Production' WHERE id = ?", (run_id,))
        conn.commit()
        return True
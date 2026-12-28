import sqlite3

DB_PATH = "company_data.db"


def create_sample_db():
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS quarterly_metrics (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            quarter TEXT NOT NULL,
            department TEXT NOT NULL,
            revenue_usd INTEGER NOT NULL,
            expenses_usd INTEGER NOT NULL,
            headcount INTEGER NOT NULL
        )
    """)

    # Clear old rows if re-run
    cursor.execute("DELETE FROM quarterly_metrics")

    sample_rows = [
        ("Q1 2026", "AI Research", 420000, 310000, 14),
        ("Q1 2026", "Cloud Infra", 680000, 450000, 22),
        ("Q2 2026", "AI Research", 590000, 340000, 18),
        ("Q2 2026", "Cloud Infra", 740000, 470000, 24),
        ("Q3 2026", "AI Research", 810000, 390000, 21),
        ("Q3 2026", "Cloud Infra", 790000, 490000, 25),
    ]

    cursor.executemany(
        """
        INSERT INTO quarterly_metrics (quarter, department, revenue_usd, expenses_usd, headcount)
        VALUES (?, ?, ?, ?, ?)
        """,
        sample_rows,
    )

    conn.commit()
    conn.close()
    print(f"Created sample SQL database at '{DB_PATH}' with {len(sample_rows)} rows.")


if __name__ == "__main__":
    create_sample_db()
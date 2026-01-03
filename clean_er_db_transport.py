import sqlite3

def drop_table(db_path: str, table_name: str, vacuum: bool = True) -> None:
    """
    Drops a table from a SQLite .db file if it exists.
    Optionally runs VACUUM to reclaim space and shrink the file.

    Parameters
    ----------
    db_path : str
        Path to the SQLite database file (e.g., 'my_database.db').
    table_name : str
        Name of the table to drop.
    vacuum : bool, optional
        If True, run VACUUM after dropping the table to reclaim disk space.
    """
    # Basic sanity check to avoid obvious SQL injection in table name
    if not table_name.isidentifier():
        raise ValueError(f"Invalid table name: {table_name!r}")

    conn = sqlite3.connect(db_path)
    try:
        cur = conn.cursor()

        # Drop the table if it exists
        drop_sql = f'DROP TABLE IF EXISTS "{table_name}";'
        cur.execute(drop_sql)
        conn.commit()

        # Optionally compact the database
        if vacuum:
            # VACUUM must run outside an open transaction; commit above ensures that.
            cur.execute("VACUUM;")
            # No data changes, but commit anyway for cleanliness
            conn.commit()
    finally:
        conn.close()

if __name__ == "__main__":
    # Example usage
    db_path = "equity_research.db"
    table_to_drop1 = "prices"
    table_to_drop2 = "labels"
    drop_table(db_path, table_to_drop1)
    drop_table(db_path, table_to_drop2)
    print(f"Table {table_to_drop1} dropped from database {db_path} (if it existed).")
    print(f"Table {table_to_drop2} dropped from database {db_path} (if it existed).")
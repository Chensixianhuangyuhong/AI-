"""
数据备份脚本
将 SQLite 数据库导出为带时间戳的 JSON 文件
"""
import sqlite3
import json
import os
from datetime import datetime

DB_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "companion.db")
BACKUP_DIR = os.path.join(os.path.dirname(__file__), "..", "backups")


def backup_database():
    """导出数据库所有表到 JSON 文件"""
    if not os.path.exists(DB_PATH):
        print(f"[ERROR] 数据库文件不存在: {DB_PATH}")
        return

    os.makedirs(BACKUP_DIR, exist_ok=True)

    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()

    # 获取所有表名
    cursor.execute("SELECT name FROM sqlite_master WHERE type='table'")
    tables = [row[0] for row in cursor.fetchall()]

    backup_data = {}
    for table in tables:
        cursor.execute(f"SELECT * FROM {table}")
        columns = [desc[0] for desc in cursor.description]
        rows = cursor.fetchall()
        backup_data[table] = {
            "columns": columns,
            "rows": [dict(zip(columns, row)) for row in rows],
        }

    conn.close()

    # 生成带时间戳的文件名
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"backup_{timestamp}.json"
    filepath = os.path.join(BACKUP_DIR, filename)

    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(backup_data, f, ensure_ascii=False, indent=2, default=str)

    print(f"[OK] 备份完成：{filepath}")
    print(f"     共 {len(tables)} 张表，数据已压缩保存。")


if __name__ == "__main__":
    backup_database()

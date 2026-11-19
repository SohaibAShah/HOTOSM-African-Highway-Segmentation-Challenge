import sqlite3, shutil, os, glob

for p in glob.glob('/mnt/c/Users/ASUS/AppData/Local/Google/Chrome/User Data/*/History'):
    tmp_db = '/tmp/chrome_history_zindi.db'
    try:
        shutil.copy2(p, tmp_db)
        conn = sqlite3.connect(tmp_db)
        c = conn.cursor()
        c.execute("SELECT url, title, datetime(last_visit_time/1000000-11644473600, 'unixepoch') as dt FROM urls WHERE url LIKE '%zindi%' ORDER BY last_visit_time DESC LIMIT 15")
        for row in c.fetchall():
            print(p, row)
    except Exception as e:
        print(e)

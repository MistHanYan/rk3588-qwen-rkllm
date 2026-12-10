import sqlite3

NEW_HASH = "$argon2i$v=19$m=4096,t=3,p=1$1xLbEgDTnyZFuEHTvKUSjA$WXN4OeWfo+KAvJZXG9KFuq7LZ04/evPhApQ04ETkXfw"
DB = "/home/mist/easytier-web/data/et.db"

db = sqlite3.connect(DB)
db.execute("PRAGMA wal_checkpoint(TRUNCATE)")
cur = db.execute("UPDATE users SET password=? WHERE username='admin'", (NEW_HASH,))
print("admin rows updated:", cur.rowcount)
db.commit()
db.execute("PRAGMA wal_checkpoint(TRUNCATE)")
print("users:", list(db.execute("select id, username from users")))
db.close()

import sqlite3

import argon2
from argon2 import PasswordHasher

# The web frontend MD5-hashes the password before sending it, so the stored
# hash must be argon2(md5(plaintext)).
MD5 = "e10adc3949ba59abbe56e057f20f883e"  # md5("123456")
NEW_HASH = PasswordHasher(
    time_cost=3, memory_cost=4096, parallelism=1, type=argon2.Type.I
).hash(MD5)

db = sqlite3.connect("/data/et.db")
db.execute("PRAGMA wal_checkpoint(TRUNCATE)")
cur = db.execute("UPDATE users SET password=? WHERE username='admin'", (NEW_HASH,))
db.commit()
print("admin rows updated:", cur.rowcount)
db.execute("PRAGMA wal_checkpoint(TRUNCATE)")
print("users:", list(db.execute("select id, username from users")))
db.close()

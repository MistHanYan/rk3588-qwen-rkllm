import argon2
from argon2 import PasswordHasher

upstream_admin = "$argon2i$v=19$m=16,t=2,p=1$Ymd1Y2FlcnQ$x0q4oZinW9S1ZB9BcaHEpQ"
ph_default = PasswordHasher()
try:
    print("upstream admin/admin:", ph_default.verify(upstream_admin, "admin"))
except Exception as e:
    print("upstream verify failed:", type(e).__name__, e)

ph = PasswordHasher(time_cost=3, memory_cost=4096, parallelism=1, type=argon2.Type.I)
print("NEW_HASH=" + ph.hash("123456"))

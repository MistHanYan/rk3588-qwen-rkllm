from argon2 import PasswordHasher

hashes = {
    "user": "$argon2i$v=19$m=16,t=2,p=1$aGVyRDBrcnRycnlaMDhkbw$449SEcv/qXf+0fnI9+fYVQ",
    "admin": "$argon2i$v=19$m=16,t=2,p=1$bW5idXl0cmY$61n+JxL4r3dwLPAEDlDdtg",
}
candidates = [
    "admin", "user", "123456", "password", "easytier", "admin123",
    "Admin123", "admin@123", "root", "et", "easytier123", "12345678",
    "adminadmin", "user123", "password123", "admin123456",
]
ph = PasswordHasher()
for name, h in hashes.items():
    for p in candidates:
        try:
            if ph.verify(h, p):
                print("MATCH", name, p)
        except Exception:
            pass
print("done")

"""
密码加密模块
使用 hashlib.pbkdf2_hmac（PBKDF2-SHA256）对用户密码进行安全哈希存储。
无需外部依赖，直接使用 Python 标准库。
"""
import hashlib
import secrets


def _salt() -> str:
    """生成一个安全的随机盐值（32字节十六进制）"""
    return secrets.token_hex(16)


def hash_password(password: str) -> str:
    """
    对原始密码进行 PBKDF2-SHA256 哈希。
    返回格式：salt$pbkdf2_hash（十六进制字符串）
    """
    salt = _salt()
    hash_value = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        salt.encode("utf-8"),
        iterations=200_000,  # OWASP 建议最低 120,000（2026 年标准）
    )
    return f"{salt}${hash_value.hex()}"


def verify_password(plain_password: str, hashed_password: str) -> bool:
    """
    验证原始密码与存储的哈希值是否匹配。
    自动从哈希串中提取盐值，重新计算后比对。
    """
    try:
        salt, hash_hex = hashed_password.split("$")
        expected = hashlib.pbkdf2_hmac(
            "sha256",
            plain_password.encode("utf-8"),
            salt.encode("utf-8"),
            iterations=200_000,
        )
        return secrets.compare_digest(expected.hex(), hash_hex)
    except (ValueError, AttributeError):
        # 格式不对或哈希串损坏，直接拒绝
        return False

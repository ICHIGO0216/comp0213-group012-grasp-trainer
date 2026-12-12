"""Account roles and password checks for Grasp Trainer."""

import hashlib
import hmac
import os


class User:
    """A user with access to their own grasps, models and reports."""

    role = "user"

    def __init__(self, user_id, username):
        """Store the account ID and username from the database."""
        self.id, self.username = user_id, username

    def can_access(self, owner_id):
        """Check whether this record belongs to the current user."""
        return owner_id == self.id


class Admin(User):
    """An administrator can manage accounts and access all records."""

    role = "admin"

    def can_access(self, owner_id):
        """Allow access regardless of who owns the record."""
        return True


ROLES = {cls.role: cls for cls in (User, Admin)}


def hash_password(password, salt=None):
    """Return the hash and salt, creating a salt if needed."""
    salt = salt or os.urandom(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode(), salt, 200_000)
    return digest, salt


def verify_password(password, stored_hash, salt):
    """Compare the two hashes in constant time using the stored salt."""
    return hmac.compare_digest(hash_password(password, salt)[0], stored_hash)

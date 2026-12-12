"""Manage user sessions, grasp runs and trained models."""

import json
import pickle
import re
import time
from datetime import datetime

from .database import Database
from .errors import AuthError, SimulationError, ValidationError
from .learning import CLASSIFIERS, GraspClassifier
from .simulation import (FEATURES, GRIPPERS, OBJECTS, GraspSampler,
                         GraspSimulator)
from .users import ROLES, Admin, User, hash_password, verify_password


def now():
    """Format the local time for database entries and reports."""
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def no_progress(done, total):
    """Ignore progress updates when no callback was supplied."""


class AppModel:
    """Manage the session and access to stored grasps and models."""

    MAX_PER_OUTCOME = 1000  # Limit for each outcome in a single run

    # Stop if one outcome is too rare to fill the run.
    ATTEMPT_LIMIT = 50
    MIN_TEST_GRASPS = 10
    MIN_PASSWORD_LENGTH = 8

    # Consecutive login failures per username
    MAX_FAILED_LOGINS = 5
    LOCK_SECONDS = 60
    OWNED_TABLES = ("grasps", "models", "reports")

    grippers, objects = list(GRIPPERS), list(OBJECTS)
    classifiers, roles = list(CLASSIFIERS), list(ROLES)

    def __init__(self, database_path="grasp_app.db"):
        """Open the database with no active session."""
        self._db = Database(database_path)
        self.user = None

        # Track the failure count and lockout expiry for each username.
        self._failures = {}

    # Users

    def register(self, username, password):
        """Register a user and return the assigned role.

        The first account gets admin access to manage other users.
        """
        first = self._db.query("SELECT 1 FROM users").empty
        role = Admin.role if first else User.role
        self._create_user(username, password, role)
        self._log(f"'{username}' registered as {role}")
        return role

    def login(self, username, password):
        """Check the credentials and start a session.

        Repeated failures temporarily lock that username. A successful
        login clears the failure count.
        """
        wrong, locked_until = self._failures.get(username, (0, 0))
        if time.monotonic() < locked_until:
            raise AuthError(
                "Too many wrong passwords. Wait a minute, then try again.")
        rows = self._db.query(
            "SELECT * FROM users WHERE username = ?", (username,))
        if rows.empty or not verify_password(
                password, rows.password_hash[0], rows.salt[0]):
            if wrong + 1 >= self.MAX_FAILED_LOGINS:
                failure = (0, time.monotonic() + self.LOCK_SECONDS)
            else:
                failure = (wrong + 1, 0)
            self._failures[username] = failure
            self._log(f"failed login as '{username}'")
            raise AuthError("Incorrect username or password.")
        self._failures.pop(username, None)
        self.user = ROLES[rows.role[0]](int(rows.id[0]), username)
        self._log("logged in")
        return self.user

    def logout(self):
        """Record the logout before clearing the current user."""
        self._log("logged out")
        self.user = None

    def users(self):
        """List account IDs, usernames and roles for administrators."""
        self._require(admin=True)
        return self._db.query("SELECT id, username, role FROM users")

    def add_user(self, username, password, role):
        """Create an account with the role chosen by an admin."""
        self._require(admin=True)
        self._create_user(username, password, role)
        self._log(f"added {role} '{username}'")

    # Grasp records

    def generate_grasps(self, gripper, obj, count, progress=no_progress):
        """Save equal numbers of successful and failed grasps.

        Once either outcome reaches count, only the other one is kept.
        The return value includes all attempts, even discarded grasps.
        """
        user = self._require()
        self._check(gripper, GRIPPERS)
        self._check(obj, OBJECTS)
        if not 1 <= count <= self.MAX_PER_OUTCOME:
            raise ValidationError(
                "The number of grasps per outcome must be 1 to "
                f"{self.MAX_PER_OUTCOME}.")

        # A trained model can outlive the grasps it was trained on.
        # Check both tables before assigning the next run number.
        run = int(self._db.query(
            "SELECT COALESCE(MAX(run), 0) + 1 AS run FROM"
            " (SELECT run FROM grasps UNION ALL SELECT run FROM models)"
        ).run[0])
        target, rows, attempts = OBJECTS[obj](), [], 0
        found = {True: 0, False: 0}
        sampler = GraspSampler(target)
        with GraspSimulator(GRIPPERS[gripper](), target) as simulator:
            while min(found.values()) < count:
                if attempts == self.ATTEMPT_LIMIT * count:
                    raise SimulationError(
                        f"Stopped after {attempts} grasps: only "
                        f"{found[True]} succeeded and {found[False]} "
                        "failed, so nothing was stored.")
                attempts += 1
                features, success = simulator.execute(sampler.sample())
                if found[success] < count:
                    found[success] += 1
                    rows.append((user.id, now(), run, gripper, obj,
                                 *features, int(success)))
                    progress(len(rows), 2 * count)
        marks = ", ".join("?" * len(rows[0]))
        self._db.execute(
            "INSERT INTO grasps (user_id, created, run, gripper, object,"
            f" {', '.join(FEATURES)}, label) VALUES ({marks})",
            rows, many=True)
        self._log(
            f"generated run {run}: {count} successful and {count} failed"
            f" grasps ({gripper}, {obj}) from {attempts} simulated")
        return attempts

    def grasps(self):
        """Return visible grasps with the label in the last column."""
        return self._visible(
            "SELECT g.id, u.username AS owner, g.user_id, created, run,"
            f" gripper, object, {', '.join(FEATURES)}, label"
            " FROM grasps g JOIN users u ON u.id = g.user_id")

    def runs(self):
        """List each run's owner, setup and outcome counts."""
        groups = self.grasps().groupby(
            ["run", "owner", "gripper", "object"], as_index=False)
        return groups["label"].agg(grasps="count", successful="sum")

    # Classifiers

    def train(self, run, kind):
        """Save the trained model and return its validation accuracy."""
        user = self._require()
        data = self.grasps()
        data = data[data.run == run]
        if data.empty:
            raise ValidationError(
                "Choose one of your grasp runs to train on.")
        gripper, obj = data.gripper.iloc[0], data.object.iloc[0]
        classifier = GraspClassifier(kind)
        classifier.train(data[FEATURES + ["label"]])
        self._db.execute(
            "INSERT INTO models (user_id, created, run, gripper, object,"
            " classifier, samples, validation_accuracy, confusion, pickle)"
            " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (user.id, now(), run, gripper, obj, kind, classifier.samples,
             classifier.accuracy, json.dumps(classifier.confusion),
             pickle.dumps(classifier)))
        self._log(f"trained {kind} on run {run} ({gripper}, {obj}):"
                  f" validation accuracy {classifier.accuracy:.0%}")
        return classifier.accuracy

    def models(self):
        """List the available models and their scores."""
        models = self._visible(
            "SELECT m.id, u.username AS owner, m.user_id, created, run,"
            " gripper, object, classifier, samples, validation_accuracy,"
            " test_accuracy, test_grasps, confusion"
            " FROM models m JOIN users u ON u.id = m.user_id")
        models["confusion"] = models["confusion"].map(json.loads)
        return models

    def test_model(self, model_id, count, progress=no_progress):
        """Measure accuracy on a fresh set of grasps.

        The classifier sees the pose before the fingers close. The lift
        then gives the actual outcome for comparison.
        """
        self._require()
        if count < self.MIN_TEST_GRASPS:
            raise ValidationError(
                f"Test on at least {self.MIN_TEST_GRASPS} grasps.")
        row = self._db.query(
            "SELECT user_id, gripper, object, pickle FROM models"
            " WHERE id = ?", (model_id,))
        if row.empty or not self.user.can_access(row.user_id[0]):
            raise ValidationError("Select one of your trained models first.")
        classifier = pickle.loads(row.pickle[0])
        target, correct = OBJECTS[row.object[0]](), 0
        sampler = GraspSampler(target)
        with GraspSimulator(GRIPPERS[row.gripper[0]](), target) as simulator:
            for done in range(count):
                features = simulator.approach(sampler.sample())
                predicted = classifier.predict(features)
                correct += predicted == simulator.grasp_and_lift()
                progress(done + 1, count)
        accuracy = correct / count
        self._db.execute(
            "UPDATE models SET test_accuracy = ?, test_grasps = ?"
            " WHERE id = ?", (accuracy, count, model_id))
        self._log(f"tested model {model_id} on {count} new grasps:"
                  f" {accuracy:.0%} predicted correctly")
        return accuracy

    # Reports and log

    def generate_report(self):
        """Save and return a report on the data this user can see."""
        user = self._require()
        grasps, models, log = self.grasps(), self.models(), self.log()
        lines = [f"Report by {user.username} ({user.role}), {now()}", "",
                 f"Grasp records: {len(grasps)}"]
        if len(grasps):
            statistics = grasps[FEATURES].describe().round(3)
            lines += ["", "Grasp runs:", self.runs().to_string(index=False),
                      "", "Feature statistics:", statistics.to_string()]
        lines += ["", f"Trained models: {len(models)}"]
        if len(models):
            columns = ["id", "owner", "run", "gripper", "object",
                       "classifier", "samples", "validation_accuracy",
                       "test_accuracy"]
            lines.append(models[columns].round(2).to_string(
                index=False, na_rep="-"))
        latest = log.head(15)[["created", "user", "action"]]
        lines += ["", "Actions per user:",
                  log.groupby("user")["action"].count().to_string(),
                  "", "Latest log entries:", latest.to_string(index=False)]
        content = "\n".join(lines)
        self._db.execute(
            "INSERT INTO reports (user_id, created, content)"
            " VALUES (?, ?, ?)", (user.id, now(), content))
        self._log("generated a report")
        return content

    def reports(self):
        """Return the reports available to the current user."""
        return self._visible(
            "SELECT r.id, u.username AS owner, r.user_id, created, content"
            " FROM reports r JOIN users u ON u.id = r.user_id")

    def log(self):
        """List visible activity from newest to oldest."""
        return self._visible(
            "SELECT l.id, created, COALESCE(u.username, '-') AS user,"
            " l.user_id, action FROM log l"
            " LEFT JOIN users u ON u.id = l.user_id ORDER BY l.id DESC")

    def delete(self, table, ids):
        """Check all selected rows before deleting any of them."""
        user = self._require()
        if table not in self.OWNED_TABLES or not ids:
            raise ValidationError("Select the items to delete first.")
        marks = ", ".join("?" * len(ids))
        owners = self._db.query(
            f"SELECT user_id FROM {table} WHERE id IN ({marks})", ids)
        if not owners.user_id.map(user.can_access).all():
            raise AuthError("You can only delete your own items.")
        self._db.execute(f"DELETE FROM {table} WHERE id IN ({marks})", ids)
        self._log(f"deleted {len(ids)} {table}")

    # Helpers

    def _require(self, admin=False):
        """Return the current user or raise AuthError on denial."""
        if self.user is None:
            raise AuthError("Please log in first.")
        if admin and not isinstance(self.user, Admin):
            raise AuthError("Only an administrator can do this.")
        return self.user

    def _visible(self, sql):
        """Filter rows by owner and remove the internal user ID."""
        rows = self._db.query(sql)
        allowed = rows.user_id.map(self._require().can_access).astype(bool)
        return rows[allowed].drop(columns="user_id").reset_index(drop=True)

    def _check(self, choice, options):
        """Check that the selected option is available."""
        if choice not in options:
            raise ValidationError(f"Unknown choice: {choice}")

    def _create_user(self, username, password, role):
        """Check the account details and save the salted hash."""
        if not re.fullmatch(r"\w{3,20}", username):
            raise ValidationError(
                "The username must be 3 to 20 letters, digits or "
                "underscores.")
        if len(password) < self.MIN_PASSWORD_LENGTH:
            raise ValidationError(
                "The password must be at least "
                f"{self.MIN_PASSWORD_LENGTH} characters long.")
        if role not in ROLES:
            raise ValidationError(f"Unknown role: {role}")
        taken = self._db.query(
            "SELECT 1 FROM users WHERE username = ?", (username,))
        if not taken.empty:
            raise ValidationError("That username is already taken.")
        self._db.execute(
            "INSERT INTO users (username, password_hash, salt, role)"
            " VALUES (?, ?, ?, ?)",
            (username, *hash_password(password), role))

    def _log(self, action):
        """Log the action with a user ID if someone is signed in."""
        self._db.execute(
            "INSERT INTO log (user_id, created, action) VALUES (?, ?, ?)",
            (self.user.id if self.user else None, now(), action))

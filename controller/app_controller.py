"""Handle requests from the Grasp Trainer window."""

import logging

from PyQt6.QtCore import QObject, QThread, pyqtSignal

from model.errors import AppError, ValidationError


class Worker(QThread):
    """Run one task without blocking the GUI thread."""

    progress = pyqtSignal(int, int)  # Completed, total
    succeeded = pyqtSignal(object)
    failed = pyqtSignal(object)

    def __init__(self, task):
        """Store the task, which takes a progress callback."""
        super().__init__()
        self._task = task

    def run(self):
        """Pass the result or exception back to the GUI thread."""
        try:
            self.succeeded.emit(self._task(self.progress.emit))
        except Exception as error:
            self.failed.emit(error)


class AppController(QObject):
    """Handle requests from the main window and update its tabs."""

    def __init__(self, model, view):
        """Fill the menus and connect the window's signals."""
        super().__init__()
        self._model, self._view = model, view
        self._worker = self._on_done = None
        view.set_choices(model.grippers, model.objects, model.classifiers,
                         model.roles)
        view.login_requested.connect(self.login)
        view.register_requested.connect(self.register)
        view.logout_requested.connect(self.logout)
        view.generate_requested.connect(self.generate)
        view.train_requested.connect(self.train)
        view.test_requested.connect(self.test)
        view.report_requested.connect(self.report)
        view.delete_requested.connect(self.delete)
        view.add_user_requested.connect(self.add_user)

    # Window actions

    def login(self, username, password):
        """Open the workspace with the signed-in user's data."""
        try:
            if not username.strip() or not password:
                raise ValidationError("Enter your username and password.")
            user = self._model.login(username.strip(), password)
            self._view.show_workspace(user.username, user.role,
                                      user.role == "admin")
            self._refresh()
        except Exception as error:
            self._report(error)

    def register(self, username, password):
        """Sign in and tell the first user about their admin role."""
        try:
            role = self._model.register(username.strip(), password)
            self.login(username, password)
            message = "Your account was created."
            if role == "admin":
                message += " As the first user, you are the administrator."
            self._view.inform(message)
        except Exception as error:
            self._report(error)

    def logout(self):
        """End the session and return to the main menu."""
        try:
            self._model.logout()
            self._view.show_menu()
        except Exception as error:
            self._report(error)

    def generate(self, gripper, obj, count):
        """Report how many attempts it took to complete the run."""
        try:
            self._run(
                lambda progress: self._model.generate_grasps(
                    gripper, obj, count, progress),
                lambda attempts: self._view.inform(
                    f"Stored {count} successful and {count} failed grasps "
                    f"(simulated {attempts} to find them)."),
                f"Simulating grasps of the {obj.lower()} with the {gripper} "
                f"until {count} successful and {count} failed are stored...")
        except Exception as error:
            self._report(error)

    def train(self, run, classifier):
        """Train on the chosen run and show the validation accuracy."""
        try:
            if not run:
                raise ValidationError(
                    "Generate grasps first: there is no run to train on yet.")
            self._run(
                lambda progress: self._model.train(run, classifier),
                lambda accuracy: self._view.inform(
                    f"Trained on run {run}. "
                    f"Validation accuracy: {accuracy:.0%}."),
                f"Training {classifier} on run {run}...")
        except Exception as error:
            self._report(error)

    def test(self, model_ids, count):
        """Test one model against new simulation results."""
        try:
            if len(model_ids) != 1:
                raise ValidationError("Select one model in the table to test.")
            self._run(
                lambda progress: self._model.test_model(
                    model_ids[0], count, progress),
                lambda accuracy: self._view.inform(
                    f"The model predicted {round(accuracy * count)} "
                    f"of {count} new grasps correctly ({accuracy:.0%})."),
                f"Testing model {model_ids[0]} on {count} new grasps...")
        except Exception as error:
            self._report(error)

    def report(self):
        """Save a report and refresh the reports tab."""
        try:
            self._model.generate_report()
            self._refresh()
        except Exception as error:
            self._report(error)

    def delete(self, kind, ids):
        """Ask for confirmation before deleting the selected rows."""
        try:
            if not ids:
                raise ValidationError("Select the rows to delete first.")
            if self._view.confirm(f"Delete the {len(ids)} selected {kind}? "
                                  "This cannot be undone."):
                self._model.delete(kind, ids)
                self._refresh()
        except Exception as error:
            self._report(error)

    def add_user(self, username, password, role):
        """Create an account and refresh the user list."""
        try:
            self._model.add_user(username.strip(), password, role)
            self._refresh()
            self._view.inform(f"Added {role} '{username.strip()}'.")
        except Exception as error:
            self._report(error)

    # Refreshes and background tasks

    def _refresh(self):
        """Reload the tables and plots for the current user."""
        self._view.show_grasps(self._model.grasps())
        self._view.show_runs(self._model.runs())
        self._view.show_models(self._model.models())
        self._view.show_reports(self._model.reports())
        if self._model.user.role == "admin":
            self._view.show_users(self._model.users())

    def _run(self, task, on_done, message):
        """Run the task and pass its result to on_done."""
        self._view.set_busy(True, message)
        self._on_done = on_done
        self._worker = Worker(task)
        self._worker.progress.connect(self._view.set_progress)
        self._worker.succeeded.connect(self._finished)
        self._worker.failed.connect(self._failed)
        self._worker.start()

    def _finished(self, result):
        """Refresh the workspace before displaying the task result."""
        try:
            self._view.set_busy(False)
            self._refresh()
            self._on_done(result)
        except Exception as error:
            self._report(error)

    def _failed(self, error):
        """Re-enable the controls and report the error."""
        self._view.set_busy(False)
        self._report(error)

    def _report(self, error):
        """Show expected errors and log unexpected exceptions."""
        if isinstance(error, AppError):
            self._view.warn(str(error))
        else:
            logging.error("Unexpected error", exc_info=error)
            self._view.fail(
                "Something went wrong and the action was not completed. "
                "The details are in app.log.")

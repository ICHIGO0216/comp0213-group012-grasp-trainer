"""Main window, account dialogs and plots for Grasp Trainer."""

import numpy as np
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtWidgets import (
    QAbstractItemView, QComboBox, QDialog, QDialogButtonBox, QFormLayout,
    QHBoxLayout, QLabel, QLineEdit, QMainWindow, QMessageBox,
    QPlainTextEdit, QProgressBar, QPushButton, QSpinBox, QStackedWidget,
    QTableWidget, QTableWidgetItem, QTabWidget, QVBoxLayout, QWidget)

TITLE = "Grasp Trainer"
ABOUT = """<h3>Grasp Trainer</h3>
<p>A training tool for robotic grasp planning. It samples grasp poses
around an object, executes them in the PyBullet physics simulator with a
choice of grippers, and trains a classifier that predicts whether a grasp
will hold.</p>
<p>COMP0213 Object-Oriented Programming for Robotics and AI, coursework
2026/27.</p>
<p><b>Developers:</b> Zhicheng Xia, Yicheng Ma, Jiaxuan Fu and Jierui Zhang</p>"""
FAQ = """<p><b>How do I log in?</b><br>Choose Login on the main menu. If
you have no account yet, enter a username and a password of at least 8
characters and press Create account. The first account created is the
administrator.</p>
<p><b>How do I create data?</b><br>On the Grasps tab choose a gripper, an
object and how many grasps of each outcome you want, then press Generate.
Grasps are simulated until that many successful and that many failed ones
are stored. Each Generate is stored as a separate run.</p>
<p><b>When is a grasp successful?</b><br>When the object is lifted and
still held, without slipping, more than three seconds later.</p>
<p><b>How do I train a model?</b><br>On the Models tab choose the grasp
run to learn from and a classifier, then press Train. Only the grasps of
that run are used.</p>
<p><b>Why can I not train a model?</b><br>Training needs a run with at
least 60 successful and 60 failed grasps. Generate a larger run.</p>
<p><b>What does testing a model do?</b><br>It samples new grasps, predicts
each outcome before the lift, and reports how many predictions were
right.</p>
<p><b>Who can see my data?</b><br>Only you and the administrators.</p>"""

# Use blue and orange to help distinguish the two outcomes.
COLOURS = {0: "tab:orange", 1: "tab:blue"}
OUTCOMES = {0: "failure", 1: "success"}
PASSWORD = QLineEdit.EchoMode.Password
OK = QDialogButtonBox.StandardButton.Ok
CANCEL = QDialogButtonBox.StandardButton.Cancel


class MainWindow(QMainWindow):
    """The main menu and tabbed workspace share a single window.

    The window sends requests to the controller via Qt signals.
    """

    # Username, password
    login_requested = pyqtSignal(str, str)
    register_requested = pyqtSignal(str, str)
    logout_requested = pyqtSignal()

    # Gripper, object, grasps per outcome
    generate_requested = pyqtSignal(str, str, int)

    # Grasp run (0: none to choose), classifier
    train_requested = pyqtSignal(int, str)

    # Selected model ids, number of grasps
    test_requested = pyqtSignal(list, int)
    report_requested = pyqtSignal()

    # Kind of item, selected ids
    delete_requested = pyqtSignal(str, list)

    # Username, password, role
    add_user_requested = pyqtSignal(str, str, str)

    def __init__(self):
        """Build both pages and start on the main menu."""
        super().__init__()
        self.setWindowTitle(TITLE)
        self.resize(1150, 700)
        self._busy = False

        # Keep the displayed data for the plots and report preview.
        self._grasps = self._models = self._reports = None
        self._pages = QStackedWidget()
        self.setCentralWidget(self._pages)
        self._pages.addWidget(self._build_menu())
        self._tabs = QTabWidget()
        self._pages.addWidget(self._tabs)
        self._tabs.addTab(self._build_grasps_tab(), "&Grasps")
        self._tabs.addTab(self._build_models_tab(), "&Models")
        self._tabs.addTab(self._build_reports_tab(), "&Reports")
        self._users_tab = self._build_users_tab()
        corner = QWidget()
        row = QHBoxLayout(corner)
        row.setContentsMargins(0, 0, 0, 0)
        self._who = QLabel()
        row.addWidget(self._who)
        row.addWidget(self._button("Log &out", self.logout_requested.emit,
                                   "Return to the main menu"))
        self._tabs.setCornerWidget(corner)
        self._progress = QProgressBar()
        self._progress.hide()
        self.statusBar().addPermanentWidget(self._progress)

    # Updates from the controller

    def set_choices(self, grippers, objects, classifiers, roles):
        """Populate the gripper, object, classifier and role lists."""
        self._gripper.addItems(grippers)
        self._object.addItems(objects)
        self._classifier.addItems(classifiers)
        self._role.addItems(roles)

    def show_menu(self):
        """Return to the main menu and clear the status bar."""
        self._pages.setCurrentIndex(0)
        self.statusBar().clearMessage()

    def show_workspace(self, username, role, is_admin):
        """Open the Grasps tab and show account controls for admins."""
        self._who.setText(f"Logged in as {username} ({role})")
        if self._tabs.indexOf(self._users_tab) >= 0:
            self._tabs.removeTab(self._tabs.indexOf(self._users_tab))
        if is_admin:
            self._tabs.addTab(self._users_tab, "&Users")
        self._tabs.setCurrentIndex(0)
        self._pages.setCurrentIndex(1)

    def show_grasps(self, grasps):
        """Update the grasp table and redraw the selected run."""
        self._grasps = grasps
        self._fill(self._grasp_table, grasps.replace({"label": OUTCOMES}))
        self._plot_grasps()

    def show_runs(self, runs):
        """Update the training choices and select any newly added run.

        Keep the selection if the run still exists and the number of
        runs has stayed the same.
        """
        chosen, known = self._run.currentData(), self._run.count()
        self._run.clear()
        for run in runs.itertuples():
            self._run.addItem(
                f"Run {run.run} ({run.owner}): {run.gripper}, {run.object}, "
                f"{run.grasps} grasps", int(run.run))
        index = self._run.findData(chosen)
        if index < 0 or len(runs) > known:
            index = len(runs) - 1
        self._run.setCurrentIndex(index)

    def show_models(self, models):
        """Select the last model in the table and plot its results."""
        self._models = models
        self._fill(self._model_table, models.drop(columns="confusion"))
        if len(models):
            self._model_table.selectRow(len(models) - 1)
        self._plot_validation()

    def show_reports(self, reports):
        """Select the last report and display its text."""
        self._reports = reports
        self._fill(self._report_table, reports.drop(columns="content"))
        if len(reports):
            self._report_table.selectRow(len(reports) - 1)
        self._show_report()

    def show_users(self, users):
        """Fill the admin tab's account table."""
        self._fill(self._user_table, users)

    def set_busy(self, busy, message=""):
        """Disable the tabs while a background task is running."""
        self._busy = busy
        self._tabs.setEnabled(not busy)
        self._progress.setVisible(busy)

        # Show an indeterminate bar until the first progress update.
        self._progress.setRange(0, 0)
        self.statusBar().showMessage(message)

    def set_progress(self, done, total):
        """Update the progress bar as trials finish."""
        self._progress.setRange(0, total)
        self._progress.setValue(done)

    def inform(self, message):
        """Show the result in a dialog and keep it in the status bar."""
        self.statusBar().showMessage(message)
        QMessageBox.information(self, TITLE, message)

    def warn(self, message):
        """Show a warning the user can act on."""
        QMessageBox.warning(self, TITLE, message)

    def fail(self, message):
        """Display an unexpected error in a critical dialog."""
        QMessageBox.critical(self, TITLE, message)

    def confirm(self, question):
        """Return True only if the user chooses Yes."""
        answer = QMessageBox.question(self, TITLE, question)
        return answer == QMessageBox.StandardButton.Yes

    def closeEvent(self, event):
        """Keep the window open until the background task finishes."""
        if self._busy:
            self.warn("Please wait until the running task has finished.")
            event.ignore()

    # Menu and tabs

    def _build_menu(self):
        """Build the login, About and FAQ menu."""
        page = QWidget()
        column = QVBoxLayout(page)
        column.addStretch()
        heading = QLabel(
            f"<center><h1>{TITLE}</h1>"
            "<p>Robotic grasp planning with PyBullet</p></center>")
        widgets = (
            heading,
            self._button("&Login", self._ask_login,
                         "Log in to use the simulator"),
            self._button("&About the Program and Developers",
                         lambda: QMessageBox.about(self, "About", ABOUT)),
            self._button("&Frequently Asked Questions (FAQ)",
                         lambda: QMessageBox.about(self, "FAQ", FAQ)))
        for widget in widgets:
            widget.setMinimumWidth(360)
            column.addWidget(widget, alignment=Qt.AlignmentFlag.AlignHCenter)
        column.addStretch()
        return page

    def _build_grasps_tab(self):
        """Add the grasp controls, records table and 3D plot."""
        self._gripper, self._object = QComboBox(), QComboBox()
        self._count = QSpinBox(minimum=10, maximum=1000, value=100,
                               singleStep=10)
        self._count.setToolTip(
            "Grasps are simulated until this many successful and "
            "this many failed ones are stored")
        self._grasp_table, self._grasp_canvas = self._table(), self._canvas()

        # Changing either selection updates the plot immediately.
        for combo in (self._gripper, self._object):
            combo.currentTextChanged.connect(lambda _: self._plot_grasps())
        controls = self._row(
            QLabel("Gri&pper:"), self._gripper,
            QLabel("Ob&ject:"), self._object,
            QLabel("&Number per outcome:"), self._count,
            self._button(
                "G&enerate",
                lambda: self.generate_requested.emit(
                    self._gripper.currentText(), self._object.currentText(),
                    self._count.value()),
                "Simulate grasps and store equal numbers of successes and "
                "failures"),
            None,
            self._button(
                "&Delete selected",
                lambda: self.delete_requested.emit(
                    "grasps", self._selected(self._grasp_table)),
                "Delete the selected grasp records"))
        return self._page(controls, self._grasp_table, self._grasp_canvas)

    def _build_models_tab(self):
        """Set up training, testing and the confusion matrix display."""
        self._run, self._classifier = QComboBox(), QComboBox()
        self._run.setToolTip(
            "Each Generate stores one run. "
            "The model is trained on the run chosen here")
        self._test_count = QSpinBox(minimum=10, maximum=500, value=20)
        self._test_count.setToolTip(
            "How many new grasps to test the model on (at least 10)")
        self._model_table, self._model_canvas = self._table(), self._canvas()
        self._model_table.itemSelectionChanged.connect(self._plot_validation)
        controls = self._row(
            QLabel("Grasp ru&n:"), self._run,
            QLabel("&Classifier:"), self._classifier,
            self._button(
                "&Train",
                lambda: self.train_requested.emit(
                    self._run.currentData() or 0,
                    self._classifier.currentText()),
                "Train a classifier on the grasps of the chosen run"),
            None,
            QLabel("Te&st grasps:"), self._test_count,
            self._button(
                "Test se&lected",
                lambda: self.test_requested.emit(
                    self._selected(self._model_table),
                    self._test_count.value()),
                "Predict and then execute new grasps with the selected "
                "model"),
            self._button(
                "&Delete selected",
                lambda: self.delete_requested.emit(
                    "models", self._selected(self._model_table)),
                "Delete the selected models"))
        return self._page(controls, self._model_table, self._model_canvas)

    def _build_reports_tab(self):
        """Show the report list beside the text preview."""
        self._report_table = self._table()
        self._report_text = QPlainTextEdit(readOnly=True)
        self._report_text.setStyleSheet(
            "font-family: Menlo, Consolas, monospace;")

        # Keep the columns in plain-text reports aligned.
        self._report_text.setLineWrapMode(QPlainTextEdit.LineWrapMode.NoWrap)
        self._report_text.setAccessibleName("Report text")
        self._report_table.itemSelectionChanged.connect(self._show_report)
        controls = self._row(
            self._button(
                "&New report", self.report_requested.emit,
                "Summarise the dataset, the models and the activity log"),
            None,
            self._button(
                "&Delete selected",
                lambda: self.delete_requested.emit(
                    "reports", self._selected(self._report_table)),
                "Delete the selected reports"))
        return self._page(controls, self._report_table, self._report_text)

    def _build_users_tab(self):
        """Build the account list and registration form for admins."""
        self._user_table, self._role = self._table(), QComboBox()
        username, password = QLineEdit(), QLineEdit(echoMode=PASSWORD)
        password.setToolTip("At least 8 characters")

        def add_user():
            """Submit the form and clear the password."""
            self.add_user_requested.emit(
                username.text(), password.text(), self._role.currentText())
            password.clear()

        controls = self._row(
            QLabel("User&name:"), username, QLabel("&Password:"), password,
            QLabel("Ro&le:"), self._role,
            self._button("&Add user", add_user),
            None)
        return self._page(controls, self._user_table)

    # Shared widgets and layouts

    def _button(self, text, action, tip=""):
        """Connect a button to a callback that takes no arguments."""
        button = QPushButton(text)
        button.clicked.connect(lambda _: action())
        button.setToolTip(tip)
        return button

    def _table(self):
        """Create a read-only table with whole-row selection."""
        table = QTableWidget()
        table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        table.setSelectionBehavior(
            QAbstractItemView.SelectionBehavior.SelectRows)
        table.setAlternatingRowColors(True)
        table.verticalHeader().hide()
        return table

    def _canvas(self):
        """Create a Matplotlib canvas for a single plot."""
        return FigureCanvasQTAgg(Figure(layout="constrained"))

    def _row(self, *widgets):
        """Lay out the controls in one row.

        Each label sets the shortcut and accessible name for the next
        control. Use None to leave a flexible gap.
        """
        row = QHBoxLayout()
        for widget, following in zip(widgets, widgets[1:] + (None,)):
            if widget is None:
                row.addStretch()
                continue
            if isinstance(widget, QLabel):
                widget.setBuddy(following)
                name = widget.text().replace("&", "").rstrip(":")
                following.setAccessibleName(name)
            row.addWidget(widget)
        return row

    def _page(self, controls, *panels):
        """Place the controls above the side-by-side panels."""
        page = QWidget()
        column = QVBoxLayout(page)
        column.addLayout(controls)
        row = QHBoxLayout()
        for panel in panels:
            row.addWidget(panel, 1)
        column.addLayout(row)
        return page

    # Tables, dialogs and plots

    def _fill(self, table, frame):
        """Fill the table, using a dash for missing values."""
        table.setRowCount(len(frame))
        table.setColumnCount(len(frame.columns))
        table.setHorizontalHeaderLabels(
            [name.replace("_", " ") for name in frame.columns])
        for row, values in enumerate(frame.itertuples(index=False)):
            for column, value in enumerate(values):
                if value is None or value != value:  # None or NaN
                    value = "-"
                if isinstance(value, float):
                    text = f"{value:.3f}"
                else:
                    text = str(value)
                table.setItem(row, column, QTableWidgetItem(text))
        table.resizeColumnsToContents()

    def _selected(self, table):
        """Read the selected row IDs from the first column."""
        return sorted({int(table.item(index.row(), 0).text())
                       for index in table.selectedIndexes()})

    def _ask_login(self):
        """Send the credentials to the login or registration handler."""
        dialog = QDialog(self)
        dialog.setWindowTitle("Login")
        username, password = QLineEdit(), QLineEdit(echoMode=PASSWORD)
        buttons = QDialogButtonBox(OK | CANCEL)
        buttons.button(OK).setText("&Log in")
        create = buttons.addButton(
            "&Create account", QDialogButtonBox.ButtonRole.ActionRole)
        create.setToolTip(
            "New here? Choose a username and a password of at least 8 "
            "characters")
        create.clicked.connect(lambda: dialog.done(2))
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        form = QFormLayout(dialog)
        form.addRow("&Username:", username)
        form.addRow("&Password:", password)
        form.addRow(buttons)
        requests = {1: self.login_requested, 2: self.register_requested}
        request = requests.get(dialog.exec())
        if request:
            request.emit(username.text(), password.text())

    def _show_report(self):
        """Preview the selected report or clear the preview."""
        selected = self._selected(self._report_table)
        reports, text = self._reports, ""
        if selected:
            text = reports.content[reports.id == selected[0]].iloc[0]
        self._report_text.setPlainText(text)

    def _plot_grasps(self):
        """Plot approaches for the latest run with this hand and object.

        Earlier runs stay in the table. The arrow colour shows whether
        each grasp succeeded.
        """
        if self._grasps is None:
            return
        figure = self._grasp_canvas.figure
        figure.clear()
        axes = figure.add_subplot(projection="3d")
        gripper, obj = self._gripper.currentText(), self._object.currentText()
        grasps = self._grasps
        grasps = grasps[(grasps.gripper == gripper) & (grasps.object == obj)]
        latest = grasps.run.max()
        grasps = grasps[grasps.run == latest]
        for label, colour in COLOURS.items():
            rows = grasps[grasps.label == label]
            roll, pitch = rows.roll.values, rows.pitch.values
            yaw = rows.yaw.values

            # Recover the hand's z-axis from the stored roll, pitch and yaw.
            back = np.array([
                np.cos(yaw) * np.sin(pitch) * np.cos(roll)
                + np.sin(yaw) * np.sin(roll),
                np.sin(yaw) * np.sin(pitch) * np.cos(roll)
                - np.cos(yaw) * np.sin(roll),
                np.cos(pitch) * np.cos(roll)])
            start = rows[["x", "y", "z"]].values.T + 0.10 * back
            axes.quiver(*start, *(-0.03 * back), color=colour,
                        label=f"{OUTCOMES[label]} ({len(rows)})")
        axes.scatter([0], [0], [0], color="black", marker="s", s=60,
                     label="object")
        title = f"{gripper}, {obj}: approach of each grasp"
        if len(grasps):
            title = f"Run {latest}: " + title
        axes.set(xlabel="x (m)", ylabel="y (m)", zlabel="z (m)",
                 xlim=(-0.12, 0.12), ylim=(-0.12, 0.12), zlim=(0, 0.16),
                 title=title)
        axes.legend(loc="upper left")

        # Leave space for the z-axis label.
        axes.set_box_aspect(None, zoom=0.85)
        self._grasp_canvas.draw_idle()

    def _plot_validation(self):
        """Plot the selected model's validation confusion matrix."""
        figure = self._model_canvas.figure
        figure.clear()
        selected = self._selected(self._model_table)
        if selected and self._models is not None:
            model = self._models[self._models.id == selected[0]].iloc[0]
            matrix = np.array(model.confusion)
            axes = figure.add_subplot()
            axes.imshow(matrix, cmap="Blues", vmin=0, vmax=2 * matrix.max())
            for (actual, predicted), count in np.ndenumerate(matrix):
                axes.text(predicted, actual, count, ha="center", va="center",
                          fontsize=18)
            names = [OUTCOMES[0], OUTCOMES[1]]

            title = (f"Model {model.id} ({model.classifier})\n"
                     f"validation accuracy {model.validation_accuracy:.0%}")
            axes.set(xticks=[0, 1], yticks=[0, 1], xticklabels=names,
                     yticklabels=names, xlabel="Predicted", ylabel="Actual",
                     title=title)
        self._model_canvas.draw_idle()

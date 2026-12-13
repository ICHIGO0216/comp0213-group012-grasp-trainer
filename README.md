# Grasp Trainer

COMP0213 · Object-Oriented Programming for Robotics and AI · Group 012

Grasp Trainer predicts whether a robot will hold an object after lifting it.
The desktop app simulates a PR2 parallel gripper or a three-finger hand
grasping a cube or a cylinder in PyBullet. You can generate labelled grasps,
inspect their poses in 3D, train a classifier and test it on new grasps.

## Installation

Use **Python 3.11** and a desktop session with a graphical display. Open a
terminal in the repository root (the folder containing `main.py`).
Keep the `assets/` folder with the code.

Create and activate a virtual environment. Choose the commands for your system.

**macOS or Linux**

```bash
python3.11 -m venv .venv
source .venv/bin/activate
```

**Windows PowerShell**

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Install the dependencies in the activated environment.

```bash
python -m pip install -r requirements.txt
```

If pip cannot build PyBullet on your system, you can use Conda instead of
the virtual environment above. This installs a prebuilt PyBullet package
before pip checks the remaining dependencies.

```bash
conda create -n grasp-trainer -c conda-forge python=3.11 pip pybullet numpy pandas scikit-learn matplotlib-base
conda activate grasp-trainer
python -m pip install -r requirements.txt
```

## Start the application

With the environment active, run the following command from the repository root.

```bash
python main.py
```

The PyQt6 window opens directly. No command-line arguments or configuration
file are required. Choose the gripper, object, sample counts and classifier
in the window.

### First login and administrator access

1. Select **Login** and enter a username (3–20 letters, digits or underscores)
   and a password of at least 8 characters.
2. Select **Create account**. The first account in a new database becomes
   the administrator. Later self-registered accounts are ordinary users.
3. For an existing account, select **Login**, enter your credentials and
   click **Log in**.

Administrators can create additional users or administrators in **Users**.
Ordinary users see only their own records. After five consecutive failed
login attempts, wait 60 seconds before trying that username again.

## Train and test a classifier

1. **Grasps** — Select **PR2 gripper** and **Cylinder**, set **Number per outcome**
   to **60** and click **Generate**. This saves one run with 60 successful and
   60 failed grasps, the minimum for training. The default of 100 per outcome
   saves 200 grasps. Simulation may take more attempts than the number saved.
2. **Models** — Select the new **Grasp run**, choose **Random forest**, **SVM**
   or **k-nearest neighbours**, then click **Train**. Select the trained model
   to inspect its five-fold validation accuracy and confusion matrix.
3. **Models** — Select one model, set **Test grasps** to **10** or more and
   click **Test selected**. The app predicts each outcome before the fingers
   close, then runs the lift test and reports test accuracy. These new trials
   are sampled without balancing the outcomes.
4. **Reports** — Click **New report** to save a summary of the runs, model
   results and activity log.

The classifier uses six values measured just before the fingers close.
These describe the gripper's position and orientation relative to the
object. A grasp succeeds if the
object finishes more than 15 cm above its initial height and moves less
than 2 cm relative to the gripper between the start and end of the 3.1 s hold.

## Watch the simulation separately

The desktop app runs physics in the background. To see the grippers move
in a PyBullet window, run the optional demo from the same environment.

```bash
python -m model.simulation
```

The demo runs three trials for each of the four gripper–object pairs and
prints the outcomes to the terminal. It does not require a login or save
training data.

## Files and team

The application stores accounts, grasps, trained models and reports in
the SQLite database `grasp_app.db`. It writes diagnostics to `app.log`.
Both files are created beside `main.py` and excluded from Git. Use a
writable project folder.

| Path | Purpose |
| --- | --- |
| `main.py` | Starts Qt and connects the three MVC layers |
| `model/` | Simulation, classification, database access and account permissions |
| `view/` | PyQt6 interface and Matplotlib plots |
| `controller/` | User requests, background tasks and interface updates |
| `assets/` | Simulation models and meshes |

See [Team contributions](CONTRIBUTIONS.md) for the workload split.

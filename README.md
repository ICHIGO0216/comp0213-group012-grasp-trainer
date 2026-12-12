# Grasp Trainer

COMP0213 group coursework on simulated robotic grasps and grasp success prediction.

## Project structure

| Path | Responsibility |
| --- | --- |
| `model/` | Grasp simulation, classification, persistence, user access and application logic |
| `controller/` | Request handling, background tasks and view updates |
| `view/` | PyQt6 interface and Matplotlib plots |
| `assets/` | URDF files and meshes for simulation |
| `docs/` | Class diagrams and supporting documentation |

## Development setup

Use a Python 3.11 environment and install the project dependencies.

```bash
python -m pip install -r requirements.txt
```

This initial scaffold contains the package structure. Once the application modules and entry point have been merged, run `python main.py` from the repository root. The application creates a local SQLite database on first use. Keep database files and logs out of version control.

## Collaboration

Start each task on a branch based on the latest main branch. Open a pull request that explains the changes and records how you tested them. Ask a teammate to review it. Update the [workload summary](CONTRIBUTIONS.md) with your own work and links to relevant pull requests.

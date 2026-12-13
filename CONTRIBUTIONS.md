# Team contributions

Two members shared the Model layer. Jierui handled the physics simulation, and Jiaxuan handled learning and data storage. Yicheng connected the Model to the View and took responsibility for accounts and error handling. Zhicheng designed the user interface and plots.

| Team member | Area | Main responsibilities | Files |
| --- | --- | --- | --- |
| Jierui Zhang | Model — simulation | Modelled the grippers and objects, sampled grasp poses and implemented the PyBullet lift test that labels each grasp. | `model/simulation.py`, `assets/` |
| Jiaxuan Fu | Model — learning and data | Implemented classifier training and evaluation, managed SQLite storage and coordinated data collection and model testing through AppModel. | `model/learning.py`, `model/database.py`, `model/app_model.py` |
| Yicheng Ma | Controller, accounts and errors | Set up the shared repository, connected interface signals to Model operations, managed background tasks and implemented authentication, access control and application exceptions. | `controller/app_controller.py`, `main.py`, `model/users.py`, `model/errors.py` |
| Zhicheng Xia | View | Built the PyQt6 window, input controls and progress display, and visualised grasp poses and classification results with Matplotlib. | `view/main_window.py` |

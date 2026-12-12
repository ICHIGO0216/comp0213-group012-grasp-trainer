"""Sample and test grasps in PyBullet.

Run `python -m model.simulation` to watch each gripper in action.
"""

import time
from abc import ABC, abstractmethod
from pathlib import Path

import numpy as np
import pybullet as p
import pybullet_data

from .errors import SimulationError

ASSETS = Path(__file__).resolve().parent.parent / "assets"
IDENTITY = (0, 0, 0, 1)

# Feature order for the gripper pose relative to the object
FEATURES = ["x", "y", "z", "roll", "pitch", "yaw"]


def z_axis(quaternion):
    """Return the local z-axis in world coordinates."""
    matrix = np.array(p.getMatrixFromQuaternion(quaternion)).reshape(3, 3)
    return matrix[:, 2]


class SimBody(ABC):
    """A gripper or object loaded from a URDF file."""

    URDF = None
    SCALE = 1.0

    def __init__(self):
        """Leave the body ID unset until PyBullet loads the URDF."""
        self._id = None

    @abstractmethod
    def load(self, position, orientation=IDENTITY):
        """Load the URDF and set the body's centre-of-mass pose."""
        self._id = p.loadURDF(str(self.URDF), globalScaling=self.SCALE)

        # The URDF origin can differ from the centre of mass.
        p.resetBasePositionAndOrientation(self._id, position, orientation)

    @property
    def pose(self):
        """Return the world position and orientation quaternion."""
        return p.getBasePositionAndOrientation(self._id)


# Objects

class GraspObject(SimBody):
    """A grasp target that starts on the ground by default."""

    HEIGHT = None  # In metres

    @property
    def centre(self):
        """Return the starting position with the base on the ground."""
        return np.array([0, 0, self.HEIGHT / 2])

    def load(self, position=None, orientation=IDENTITY):
        """Place the object and set its mass and friction."""
        if position is None:
            position = self.centre
        super().load(position, orientation)
        p.changeDynamics(self._id, -1, mass=0.1, lateralFriction=1.0)


class Cube(GraspObject):
    """A cube with sides of 6 cm."""

    URDF = ASSETS / "cube_small.urdf"
    HEIGHT = 0.06


class Cylinder(GraspObject):
    """An upright cylinder 10 cm tall and 5 cm across."""

    URDF = ASSETS / "cylinder.urdf"
    SCALE = 0.5
    HEIGHT = 0.10


# Grippers

class Gripper(SimBody):
    """A gripper positioned by the point between its fingertips.

    Both hands use a grasp frame with the z-axis pointing back along
    the fingers. A downward grasp has zero roll and pitch. PyBullet
    moves the base through a fixed constraint, so each hand supplies
    its own offset and rotation from the base to the grasp frame.
    """

    # Position and orientation of the grasp frame relative to the base
    GRASP_FRAME = None
    HOLD_FORCE = 300  # Force limit for the base constraint

    def load(self, position, orientation=IDENTITY):
        """Place the open hand at the requested grasp pose."""
        base = self._base_pose(position, orientation)
        super().load(*base)
        self._constraint = p.createConstraint(
            self._id, -1, -1, -1, p.JOINT_FIXED, [0, 0, 0], [0, 0, 0],
            base[0], childFrameOrientation=base[1])
        self.open(instantly=True)

    def move(self, position, orientation):
        """Set the target for the next simulation steps."""
        p.changeConstraint(
            self._constraint, *self._base_pose(position, orientation),
            maxForce=self.HOLD_FORCE)

    @property
    def pose(self):
        """Return the grasp pose in world coordinates."""
        return p.multiplyTransforms(*super().pose, *self.GRASP_FRAME)

    def _base_pose(self, position, orientation):
        """Find the base pose for the requested grasp pose."""
        return p.multiplyTransforms(
            position, orientation, *p.invertTransform(*self.GRASP_FRAME))

    def _set_joints(self, joints, angle, force, instantly=False):
        """Drive a group of joints towards the same angle.

        Use instantly=True when setting the starting pose to skip the
        opening motion.
        """
        for joint in joints:
            if instantly:
                p.resetJointState(self._id, joint, angle)
            p.setJointMotorControl2(
                self._id, joint, p.POSITION_CONTROL, targetPosition=angle,
                force=force, maxVelocity=1)

    @abstractmethod
    def open(self, instantly=False):
        """Open the hand, optionally skipping the opening motion."""

    @abstractmethod
    def close(self):
        """Close the hand around the target."""


class PR2Gripper(Gripper):
    """PyBullet's PR2 gripper with fingers along the base x-axis."""

    URDF = "pr2_gripper.urdf"
    GRASP_FRAME = ((0.30, 0, 0),
                   p.getQuaternionFromEuler([-np.pi / 2, 0, np.pi / 2]))
    FINGERS = (0, 2)

    def open(self, instantly=False):
        """Open both PR2 fingers to their starting angle."""
        self._set_joints(self.FINGERS, 0.548, 20, instantly)

    def close(self):
        """Close both fingers with the same force limit."""
        self._set_joints(self.FINGERS, 0.0, 20)


class ThreeFingerGripper(Gripper):
    """A Schunk SDH hand with two fingers opposite a thumb.

    The fingers point along the base frame's z-axis.
    """

    URDF = ASSETS / "sdh" / "sdh.urdf"
    GRASP_FRAME = (-0.01, 0, 0.186), p.getQuaternionFromEuler([np.pi, 0, 0])
    FINGERS, THUMB, TIPS = (1, 4), (7,), (2, 5, 8)

    def open(self, instantly=False):
        """Open all three fingers while keeping the tips upright."""
        self._set_joints(self.FINGERS + self.THUMB, -0.6, 10, instantly)
        self._set_joints(self.TIPS, 0.6, 10, instantly)

    def close(self):
        """Close the two fingers against the thumb.

        The thumb has a higher force limit to keep it in place. With
        equal limits on both sides, the object tends to drift.
        """
        self._set_joints(self.THUMB, -0.2, 20)
        self._set_joints(self.FINGERS, 0.3, 2)
        self._set_joints(self.TIPS, 0.2, 10)


# Sampling

class GraspSampler:
    """Sample approach directions above the object.

    Each grasp starts with a direction on a spherical cap and a random
    spin about that direction. Varying the reach and position lets the
    hand miss the object as well as pick it up.
    """

    MAX_TILT = np.radians(45)
    DISTANCE_NOISE = 0.015  # Standard deviation, in metres
    POSITION_NOISE = 0.010  # Standard deviation per axis, in metres

    def __init__(self, obj, seed=None):
        """Use a fixed seed to repeat the same sequence of grasps."""
        self._obj = obj
        self._rng = np.random.default_rng(seed)

    def sample(self):
        """Return the target position and orientation quaternion."""
        rng = self._rng

        # Sampling the cosine uniformly avoids crowding near the pole.
        tilt = np.arccos(rng.uniform(np.cos(self.MAX_TILT), 1))
        azimuth, spin = rng.uniform(-np.pi, np.pi, 2)

        # Align the z-axis with the approach direction, then spin about it.
        orientation = p.multiplyTransforms(
            [0, 0, 0], p.getQuaternionFromEuler([0, tilt, azimuth]),
            [0, 0, 0], p.getQuaternionFromEuler([0, 0, spin]))[1]
        position = (self._obj.centre
                    + rng.normal(0, self.DISTANCE_NOISE) * z_axis(orientation)
                    + rng.normal(0, self.POSITION_NOISE, 3))
        return position, orientation


# Execution

class GraspSimulator:
    """Run grasp trials with one gripper and one object.

    A `with` block closes the PyBullet connection after the trials.

        with GraspSimulator(PR2Gripper(), Cube()) as simulator:
            features, success = simulator.execute(pose)
    """

    STEP = 1 / 240  # In seconds

    # Start this far back along the hand's z-axis (metres).
    APPROACH_DISTANCE = 0.10
    LIFT_HEIGHT = 0.30  # In metres
    HOLD_SECONDS = 3.1  # Just over the required three seconds

    # Maximum allowed change in the object's position in the hand (m)
    MAX_SLIP = 0.02

    def __init__(self, gripper, obj, gui=False):
        """Set up a trial with an optional PyBullet window."""
        self.gripper, self.obj, self._gui = gripper, obj, gui
        self._grasp_pose = None

        # Time of the next physics step in GUI mode.
        self._clock = 0

    def __enter__(self):
        """Connect to PyBullet and locate its built-in models."""
        try:
            p.connect(p.GUI if self._gui else p.DIRECT)
        except p.error as error:
            raise SimulationError(
                f"Could not start PyBullet: {error}") from error
        p.setAdditionalSearchPath(pybullet_data.getDataPath())
        return self

    def __exit__(self, *exc):
        """Close the connection even if a trial failed."""
        p.disconnect()

    def execute(self, pose):
        """Return the pose features and outcome of a single grasp."""
        return self.approach(pose), self.grasp_and_lift()

    def approach(self, pose):
        """Approach with the fingers open and measure the relative pose.

        The classifier uses this measurement before the hand closes.
        """
        try:
            position, orientation = np.array(pose[0]), pose[1]
            start = position + self.APPROACH_DISTANCE * z_axis(orientation)
            p.resetSimulation()
            p.setGravity(0, 0, -9.81)
            p.loadURDF("plane.urdf")
            self.obj.load()
            self.gripper.load(start, orientation)
            self._clock = time.perf_counter()
            self._step(0.2)
            self._move(start, position, orientation, seconds=1.0)
            self._grasp_pose = position, orientation
            relative = p.multiplyTransforms(
                *p.invertTransform(*self.obj.pose), *self.gripper.pose)
            return [*relative[0], *p.getEulerFromQuaternion(relative[1])]
        except p.error as error:
            raise SimulationError(f"PyBullet failed: {error}") from error

    def grasp_and_lift(self):
        """Check the height and slip after lifting the object."""
        try:
            position, orientation = self._grasp_pose
            self.gripper.close()
            self._step(1.0)
            self._move(position, position + [0, 0, self.LIFT_HEIGHT],
                       orientation, seconds=1.5)
            before = self._object_in_hand()
            self._step(self.HOLD_SECONDS)
            height = self.obj.pose[0][2] - self.obj.centre[2]
            lifted = height > self.LIFT_HEIGHT / 2
            slip = np.linalg.norm(self._object_in_hand() - before)
            return bool(lifted and slip < self.MAX_SLIP)
        except p.error as error:
            raise SimulationError(f"PyBullet failed: {error}") from error

    def _object_in_hand(self):
        """Return the object's position relative to the hand."""
        return np.array(p.multiplyTransforms(
            *p.invertTransform(*self.gripper.pose), *self.obj.pose)[0])

    def _move(self, start, end, orientation, seconds):
        """Move in a straight line without rotating the hand."""
        for position in np.linspace(start, end, round(seconds / self.STEP)):
            self.gripper.move(position, orientation)
            self._step(self.STEP)

    def _step(self, seconds):
        """Advance the simulation, pacing GUI trials in real time."""
        for _ in range(round(seconds / self.STEP)):
            p.stepSimulation()
            if self._gui:
                self._clock += self.STEP
                time.sleep(max(0, self._clock - time.perf_counter()))


GRIPPERS = {
    "PR2 gripper": PR2Gripper,
    "Three-finger hand": ThreeFingerGripper,
}
OBJECTS = {"Cube": Cube, "Cylinder": Cylinder}


def demo():
    """Show three trials for each combination of gripper and object."""
    for gripper_name, gripper_class in GRIPPERS.items():
        for object_name, object_class in OBJECTS.items():
            sampler = GraspSampler(object_class())
            simulator = GraspSimulator(gripper_class(), object_class(),
                                       gui=True)
            with simulator:
                for _ in range(3):
                    success = simulator.execute(sampler.sample())[1]
                    print(gripper_name, object_name,
                          "success" if success else "failure")


if __name__ == "__main__":
    demo()

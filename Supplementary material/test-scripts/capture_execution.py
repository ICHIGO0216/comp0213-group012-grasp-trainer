"""Render the three stages of noisy trial 142 from the sampling experiment."""

import numpy as np
import pybullet as p
from PIL import Image

from experiment_data import OUTPUT_ROOT
from model.simulation import Cube, GraspSampler, GraspSimulator, ThreeFingerGripper

OUTPUT = OUTPUT_ROOT / 'execution'


def floor_box(half_extents, centre, colour):
    """Add a visual marker without changing the collision geometry."""
    # Visual geometry only. The original PyBullet plane still handles contacts.
    shape = p.createVisualShape(p.GEOM_BOX, halfExtents=half_extents,
                                rgbaColor=[*colour, 1])
    p.createMultiBody(baseVisualShapeIndex=shape, basePosition=centre)


class Capture(GraspSimulator):
    """Record the original simulator at three stages for Figure 4."""

    def setup_view(self):
        """Colour the bodies and draw a ground grid."""
        p.changeVisualShape(0, -1, rgbaColor=[1, 1, 1, 0])
        floor_box([.43, .43, .003], [0, 0, -.003], [.91, .94, .97])
        for k in range(-7, 8):
            floor_box([.00065, .43, .0001], [k*.06, 0, .0001], [.83, .86, .90])
            floor_box([.43, .00065, .0001], [0, k*.06, .0001], [.83, .86, .90])
        p.changeVisualShape(self.obj._id, -1, rgbaColor=[1, .325, .08, 1])
        for link in range(-1, p.getNumJoints(self.gripper._id)):
            colour = [.35, .46, .58, 1]
            if link == -1:
                colour = [.65, .737, .80, 1]
            elif link in self.gripper.TIPS:
                colour = [.16, .25, .36, 1]
            p.changeVisualShape(self.gripper._id, link, rgbaColor=colour)

    def _step(self, seconds):
        """Capture the three key stages after stepping the simulation."""
        super()._step(seconds)
        # The simulator advances individual movement steps at 1/240 s.
        if seconds == 0.2:
            self.setup_view()
            self.capture('approach')
        elif seconds == 1.0:
            self.capture('grasp')
        elif seconds == self.HOLD_SECONDS:
            self.capture('lift')

    def capture(self, stage):
        """Save a frame at the current stage from the fixed camera."""
        width, height = 1040, 1900
        view = p.computeViewMatrixFromYawPitchRoll([0, 0, .285], 2.4, 40, -13, 0, 2)
        projection = p.computeProjectionMatrixFOV(15, width / height, .03, 10)
        pixels = p.getCameraImage(
            width, height, viewMatrix=view, projectionMatrix=projection,
            shadow=1, lightDirection=[-3, -4, 8], lightAmbientCoeff=.57,
            lightDiffuseCoeff=.49, lightSpecularCoeff=.01,
            renderer=p.ER_TINY_RENDERER)[2]
        Image.fromarray(np.asarray(pixels).reshape(height, width, 4)).save(
            OUTPUT / (stage + '.png'))
        print(stage, 'cube centre (m)', self.obj.pose[0])

    def _object_in_hand(self):
        """Log the object displacement across the hold."""
        value = super()._object_in_hand()
        if hasattr(self, 'before_hold'):
            print('Net displacement during hold (mm)', np.linalg.norm(value - self.before_hold)*1000)
        self.before_hold = value
        return value


if __name__ == '__main__':
    OUTPUT.mkdir(exist_ok=True, parents=True)
    cube = Cube()
    sampler = GraspSampler(cube, seed=42)
    for _ in range(142):
        pose = sampler.sample()
    with Capture(ThreeFingerGripper(), cube) as simulator:
        _, success = simulator.execute(pose)
        if not success:
            raise RuntimeError('Trial 142 failed the lift test on this system.')
        print('Successful lift. Frames saved in', OUTPUT)

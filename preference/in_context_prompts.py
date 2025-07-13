CAN_EXAMPLE_RESPONSE = """Frame 1 Description: The front view shows the robot arm hovering over the red can, and the robot arm seems to be tilted. The wrist view shows the red can partially visible.
Frame 2 Description: The front view shows the robot arm hovering over the red can. The wrist view shows the red can fully visible.
Frame of choice: Frame 2
Reasoning: Frame 2 shows the robot arm more clearly aligned with the red can, as evidenced by the front view. This alignment indicates that the robot is better positioned to grasp the can, making it closer to completing the task.
"""

SQUARE_EXAMPLE_RESPONSE = """Frame 1 Description: The front view shows the gripper is open and the square nut has been placed on the rod. The wrist view also shows the square nut partially visible in the frame.
Frame 2 Description: The front view shows the robot arm hovering above the square nut, with the gripper open. The square nut does not appear to have been lifted yet and is still far from the rod. The wrist view shows the square nut partially visible.
Frame of choice: Frame 1
Reasoning: In Frame 1, the square nut is being placed on the rod, which represents task completion, while Frame 2 shows the square nut still on the ground, not being lifted yet.
"""
prompt = """You are given two sequences of images. Each sequence depicts the robot arm attempting to complete the task of {task_description}.
Compare the two sequences and determine which sequence shows the robot arm closer to successfully completing the task.

Format your response as follows:
Sequence 1 Description:
Sequence 2 Description:
Frame of choice: Sequence 1, Sequence 2, or Indifferent
Reasoning:
"""

TASK_DESCRIPTIONS = {2: "putting the black bowl in the top drawer of the cabinet",
 35: "opening the microwave",
 48: "picking up the ketchup (not can) and put it in the basket",
 67: "putting the white mug on the left plate"}

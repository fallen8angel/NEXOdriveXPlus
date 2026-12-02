# KYD rightmost-lane evidence — NEXO shadow stage

Reference: https://github.com/multikyd/openpilot/commit/0369b5c44fb14524e4f584b0e437f044bd460708

This stage ports the rightmost-lane evidence concept, not KYD camera profiles
or steering offsets. NEXO has a different lane planner and calibration.
Existing path, MPC, model, CAN outputs, safety limits and Jetson are unchanged.
No new Params or activation switch.

The existing lateralPlan.latDebugText includes RML(shadow)=unknown,
confirming, right-strong or right-weak. Confirmation requires 1.5 seconds
of successive fresh model frames; repeated frames do not advance it.
Any invalid input, driver steering, indicators or loss of geometry clears it.
The Hyundai CAN white-line field must be present; zero/unknown is rejected.
Model road edges are not obstacle detection. Never treat the status as an
instruction to change lanes, move right or ignore actual road conditions.

Validation: run
`python -m unittest openpilot.selfdrive.controls.tests.test_rightmost_lane_shadow`.
Before considering any control change, replay NEXO logs with faded/clear
paint, merges, narrow roads, shoulder, intersections, road works and missing
CAN signals; compare against manually labelled ground truth and confirm
unchanged paths and commands. Then require a closed-loop safety evaluation
and qualified controlled-course review. No public-road experimental control
activation is proposed by this patch.

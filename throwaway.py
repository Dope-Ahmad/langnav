CONTROL_DECIMATION = 8   # policy acts at 240/8 = 30 Hz

def step(self, action):
    action = np.clip(action, -1.0, 1.0).astype(np.float32)
    target_velocities = action * self.MAX_WHEEL_VELOCITY

    for _ in range(self.CONTROL_DECIMATION):
        p.setJointMotorControlArray(
            bodyUniqueId=self.husky_id,
            jointIndices=self.wheel_joints,
            controlMode=p.VELOCITY_CONTROL,
            targetVelocities=target_velocities.tolist(),
            forces=[self.MAX_WHEEL_FORCE] * 4,
            physicsClientId=self.client,
        )
        p.stepSimulation(physicsClientId=self.client)
        if self.render_mode == "human":
            time.sleep(1.0 / 240.0)
    # ... rest unchanged
#!/usr/bin/env python
# -*- coding: utf-8 -*-

# admittance control in x and y based on the estimated external force
#   M dv/dt + D v = F
# the reference position and velocity are sent via RobotInterface.
# z is held at the height when the admittance control starts, and yaw is kept by the original controller.

import numpy as np
import rospy
from aerial_robot_base.robot_interface import RobotInterface
from geometry_msgs.msg import WrenchStamped


class AdmittanceControl:
    def __init__(self):
        self.all_time=0
        self.ri = RobotInterface(robot_ns=rospy.get_param("~robot_ns", "/gimbalrotor"))
        self.rate = rospy.get_param("~rate", 100.0)  # [Hz]
        self.mass = rospy.get_param("~mass", 0.5)  # virtual mass M [kg]
        self.damping = rospy.get_param("~damping", 4.0)  # virtual damping D [Ns/m]
        self.deadband = rospy.get_param("~deadband", 1.0)  # ignore the force smaller than this [N]
        self.deadband_center = np.zeros(2)
        self.max_vel = rospy.get_param("~max_vel", 0.5)  # [m/s]
        self.max_pos_err = rospy.get_param("~max_pos_err", 0.3)  # max distance from the robot to the reference [m]
        self.calib_duration = rospy.get_param("~calib_duration", 2.0)  # [s]
        self.cutoff_duration = rospy.get_param("~cutoff_duration", 1.0)  # [s]
        self.last_time=0
        self.last_force=np.zeros(2)

        self.force = None  # estimated external force [fx, fy] in world frame
        self.reset()

        rospy.Subscriber(self.ri.robot_ns + "/estimated_external_wrench", WrenchStamped, self.wrenchCallback)

    def reset(self):
        self.ref_pos = None  # [x, y, z]
        self.ref_vel = np.zeros(2)
        self.bias = None  # offset of the estimation without contact
        self.calib_samples = []

    def wrenchCallback(self, msg):
        # TODO: msg.wrench.force（world座標系）の x, y 成分を2次元の np.array にして self.force に入れる
       
        self.force = np.array([msg.wrench.force.x,msg.wrench.force.y])

    def update(self, dt):
        
        if self.force is None:
            rospy.logwarn_throttle(5.0, "no external force is received, check wrenchCallback")
            return
        if self.ri.getFlightState() != self.ri.HOVER_STATE:
            self.reset()
            return
        pos = self.ri.getCogPos()

        # 1. average the estimation in hovering without contact, and use it as the bias
        if self.ref_pos is None:
            rospy.loginfo("start bias calibration for %.1f [s], do not touch the robot", self.calib_duration)
            self.ref_pos = pos.copy()
            self.calib_end_time = rospy.Time.now() + rospy.Duration(self.calib_duration)
        if self.bias is None:
            self.calib_samples.append(self.force)
            if rospy.Time.now() < self.calib_end_time:
                return
            self.bias = np.mean(self.calib_samples, axis=0)
            rospy.loginfo("bias: %s [N], start admittance control", np.round(self.bias, 3))

        # 2. remove the bias and the small force (noise)
        #    the bias is removed in world frame, assuming that the attitude in hovering does not change much
        force = self.force - self.bias
        norm = np.linalg.norm(force-self.deadband_center)
        if norm < self.deadband:
            self.deadband_center/=1.005
            force = np.zeros(2)
        else:
            force *= (norm - self.deadband ) / norm  # keep the direction
            self.deadband_center-=force*0.01
            center_norm=np.linalg.norm(self.deadband_center)
            if center_norm>self.deadband*0.6:
                self.deadband_center*=self.deadband*0.6/center_norm

        # 3. admittance: M dv/dt + D v = F
        # TODO: 上の式を時間刻み dt で離散化して（オイラー法など）、次の2つを更新する
        #   - self.ref_vel: 目標速度 [vx, vy] [m/s]。force, self.mass, self.damping を使う
        #   - self.ref_pos[:2]: 目標位置 [x, y] [m]。self.ref_vel を積分する
        self.ref_vel += (force - self.damping * self.ref_vel) * dt / self.mass
        self.ref_pos[:2] += self.ref_vel * dt

        # safety limits (do not remove)
        speed = np.linalg.norm(self.ref_vel)
        if speed > self.max_vel:
            self.ref_vel *= self.max_vel / speed
        err = self.ref_pos[:2] - pos[:2]
        if np.linalg.norm(err) > self.max_pos_err:
            # keep the reference close to the robot, e.g., when the robot is blocked by the environment
            self.ref_pos[:2] = pos[:2] + err * self.max_pos_err / np.linalg.norm(err)

        # 4. send the reference position and velocity (yaw is not sent, so it is kept)
        # TODO: self.ri.navigate(pos=..., lin_vel=...) で目標を送る。どちらも3次元 [x, y, z] で渡す
        #   - pos: self.ref_pos（z は開始時の高さのまま）
        #   - lin_vel: self.ref_vel に z 方向の速度 0 を足したもの
        past=self.all_time
        self.all_time+=dt
        if int(past)!=int(self.all_time):
            print(f"""[admittance_control]
time:{self.all_time}
force: {self.force}
speed: {speed}
ref_pos: {self.ref_pos}
vel: {self.ref_vel}
deadband_center: {self.deadband_center}
""")
        
        self.ri.navigate(pos = self.ref_pos , lin_vel= np.array(self.ref_vel.tolist()+[0.0]))

    def run(self):
        rate = rospy.Rate(self.rate)
        while not rospy.is_shutdown():
            self.update(1.0 / self.rate)
            rate.sleep()


if __name__ == "__main__":
    rospy.init_node("admittance_control")
    AdmittanceControl().run()

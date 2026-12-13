#!/usr/bin/env python
# -*- coding: utf-8 -*-

# admittance control in x and y based on the estimated external force
#   M dv/dt + D v = F
# the reference position and velocity are sent to the flight navigator.
# z and yaw are kept by the original controller.

import numpy as np
import rospy
from aerial_robot_msgs.msg import FlightNav
from geometry_msgs.msg import WrenchStamped
from nav_msgs.msg import Odometry
from std_msgs.msg import UInt8

HOVER_STATE = 5  # aerial_robot_navigation::HOVER_STATE


class AdmittanceControl:
    def __init__(self):
        robot_ns = rospy.get_param("~robot_ns", "gimbalrotor")
        self.rate = rospy.get_param("~rate", 100.0)  # [Hz]
        self.mass = rospy.get_param("~mass", 2.0)  # virtual mass M [kg]
        self.damping = rospy.get_param("~damping", 4.0)  # virtual damping D [Ns/m]
        self.deadband = rospy.get_param("~deadband", 0.5)  # ignore the force smaller than this [N]
        self.max_vel = rospy.get_param("~max_vel", 0.5)  # [m/s]
        self.max_pos_err = rospy.get_param("~max_pos_err", 0.3)  # max distance from the robot to the reference [m]
        self.calib_duration = rospy.get_param("~calib_duration", 2.0)  # [s]

        self.flight_state = None
        self.pos = None  # current position [x, y]
        self.force = None  # estimated external force [fx, fy] in world frame
        self.reset()

        self.nav_pub = rospy.Publisher("/" + robot_ns + "/uav/nav", FlightNav, queue_size=1)
        rospy.Subscriber("/" + robot_ns + "/flight_state", UInt8, self.flightStateCallback)
        rospy.Subscriber("/" + robot_ns + "/uav/cog/odom", Odometry, self.odomCallback)
        rospy.Subscriber("/" + robot_ns + "/estimated_external_wrench", WrenchStamped, self.wrenchCallback)

    def reset(self):
        self.ref_pos = None
        self.ref_vel = np.zeros(2)
        self.bias = None  # offset of the estimation without contact
        self.calib_samples = []

    def flightStateCallback(self, msg):
        self.flight_state = msg.data

    def odomCallback(self, msg):
        self.pos = np.array([msg.pose.pose.position.x, msg.pose.pose.position.y])

    def wrenchCallback(self, msg):
        self.force = np.array([msg.wrench.force.x, msg.wrench.force.y])

    def update(self, dt):
        if self.flight_state != HOVER_STATE or self.pos is None or self.force is None:
            self.reset()
            return

        # 1. average the estimation in hovering without contact, and use it as the bias
        if self.ref_pos is None:
            rospy.loginfo("start bias calibration for %.1f [s], do not touch the robot", self.calib_duration)
            self.ref_pos = self.pos.copy()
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
        norm = np.linalg.norm(force)
        if norm < self.deadband:
            force = np.zeros(2)
        else:
            force *= (norm - self.deadband) / norm  # keep the direction

        # 3. admittance: M dv/dt + D v = F
        self.ref_vel += (force - self.damping * self.ref_vel) / self.mass * dt
        speed = np.linalg.norm(self.ref_vel)
        if speed > self.max_vel:
            self.ref_vel *= self.max_vel / speed
        self.ref_pos += self.ref_vel * dt

        # keep the reference close to the robot, e.g., when the robot is blocked by the environment
        err = self.ref_pos - self.pos
        if np.linalg.norm(err) > self.max_pos_err:
            self.ref_pos = self.pos + err * self.max_pos_err / np.linalg.norm(err)

        # 4. send the reference to the flight navigator
        msg = FlightNav()
        msg.header.stamp = rospy.Time.now()
        msg.control_frame = FlightNav.WORLD_FRAME
        msg.target = FlightNav.COG
        msg.pos_xy_nav_mode = FlightNav.POS_VEL_MODE
        msg.target_pos_x, msg.target_pos_y = self.ref_pos
        msg.target_vel_x, msg.target_vel_y = self.ref_vel
        msg.yaw_nav_mode = FlightNav.NO_NAVIGATION
        msg.pos_z_nav_mode = FlightNav.NO_NAVIGATION
        self.nav_pub.publish(msg)

    def run(self):
        rate = rospy.Rate(self.rate)
        while not rospy.is_shutdown():
            self.update(1.0 / self.rate)
            rate.sleep()


if __name__ == "__main__":
    rospy.init_node("admittance_control")
    AdmittanceControl().run()

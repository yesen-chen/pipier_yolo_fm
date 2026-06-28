#!/usr/bin/env python3
# -*-coding:utf8-*-
# 双臂 CAN 诊断 + 末端位姿打印。需先配置 can0/can1：
#   sudo ip link set can0 down && sudo ip link set can0 type can bitrate 1000000 && sudo ip link set can0 up
#   sudo ip link set can1 down && sudo ip link set can1 type can bitrate 1000000 && sudo ip link set can1 up
import subprocess
import time

from piper_sdk import C_PiperInterface_V2, LogLevel


def check_can_interface(name: str) -> str:
    try:
        out = subprocess.check_output(
            ["ip", "-details", "link", "show", name],
            stderr=subprocess.STDOUT,
            text=True,
        )
        up = "state UP" in out
        bitrate = "unknown"
        for line in out.splitlines():
            if "bitrate" in line:
                bitrate = line.strip()
                break
        return f"{'UP' if up else 'DOWN'}, {bitrate}"
    except subprocess.CalledProcessError:
        return "NOT FOUND"


def format_end_pose(pose_msg) -> str:
    p = pose_msg.end_pose
    return (
        f"xyz(mm)=({p.X_axis * 1e-3:.2f}, {p.Y_axis * 1e-3:.2f}, {p.Z_axis * 1e-3:.2f}) "
        f"rpy(deg)=({p.RX_axis * 1e-3:.2f}, {p.RY_axis * 1e-3:.2f}, {p.RZ_axis * 1e-3:.2f}) "
        f"Hz={pose_msg.Hz:.1f}"
    )


def format_joints(joint_msg) -> str:
    j = joint_msg.joint_state
    return (
        f"J=[{j.joint_1 * 1e-3:.1f}, {j.joint_2 * 1e-3:.1f}, {j.joint_3 * 1e-3:.1f}, "
        f"{j.joint_4 * 1e-3:.1f}, {j.joint_5 * 1e-3:.1f}, {j.joint_6 * 1e-3:.1f}] deg "
        f"Hz={joint_msg.Hz:.1f}"
    )


def arm_status(label: str, arm: C_PiperInterface_V2) -> str:
    can_fps = arm.GetCanFps()
    joints = arm.GetArmJointMsgs()
    pose = arm.GetArmEndPoseMsgs()
    ok = can_fps > 0 or joints.Hz > 0
    status = "OK" if ok else "NO DATA"
    return (
        f"[{label}] {status} | CAN_FPS={can_fps:.0f} | "
        f"joints: {format_joints(joints)} | pose: {format_end_pose(pose)}"
    )


if __name__ == "__main__":
    print("=== CAN 接口状态 ===")
    print(f"can0: {check_can_interface('can0')}")
    print(f"can1: {check_can_interface('can1')}")
    print("ip -br link show type can:", end=" ")
    try:
        print(subprocess.check_output(["ip", "-br", "link", "show", "type", "can"], text=True).strip())
    except subprocess.CalledProcessError:
        print("(none)")
    print()

    arm0 = C_PiperInterface_V2("can0", judge_flag=False, logger_level=LogLevel.ERROR)
    arm1 = C_PiperInterface_V2("can1", judge_flag=False, logger_level=LogLevel.ERROR)
    arm0.ConnectPort(piper_init=False)
    arm1.ConnectPort(piper_init=False)

    print("等待 CAN 数据 (3s)...")
    time.sleep(3)

    if arm0.GetCanFps() == 0 and arm1.GetCanFps() == 0:
        print(
            "\n⚠  两条臂均无 CAN 数据。请检查：\n"
            "  1) 两个 USB-CAN 都已插入，运行: ip -br link show type can  (应看到 can0 can1)\n"
            "  2) 两条臂都已 24V 上电\n"
            "  3) 各 CAN 盒只接一条臂，bitrate 均为 1000000\n"
            "  4) 用 candump can0 / candump can1 确认有帧\n"
        )

    while True:
        print(arm_status("arm0/can0", arm0))
        print(arm_status("arm1/can1", arm1))
        print("---")
        time.sleep(0.5)

from dataclasses import dataclass

from ..config import TeleoperatorConfig


@TeleoperatorConfig.register_subclass("piper_leader")
@dataclass
class PiperLeaderConfig(TeleoperatorConfig):
    can_name: str = "can0"
    # 进入示教（柔顺）方式：
    #   "button"  ：由人按机械臂上的物理示教键进入示教（按键灯常亮），代码不主动使能/下使能；
    #   "software"：connect() 时通过 SDK MotionCtrl_1 进入拖动示教，disconnect() 时退出。
    teach_mode: str = "button"

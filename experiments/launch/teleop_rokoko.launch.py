from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import Command, LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
import os
from ament_index_python.packages import get_package_share_directory

# Teleoperate the ORCA v2 hand (and the Franka arm) or the baby hand with the Rokoko glove, without recording.
# Use it to test the teleop before recording demonstrations with record_demonstration.launch.py.
#
# ros2 launch experiments teleop_rokoko.launch.py
# ros2 launch experiments teleop_rokoko.launch.py enable_hand_controller:=false  # hand controller runs elsewhere
# ros2 launch experiments teleop_rokoko.launch.py hand:=baby  # the baby hand: no arm teleop by default
# On macOS add enable_keyboard_runner:=false (it opens a gnome-terminal); the retargeter then runs from the start.


def _hand_robot_description(hand_name, hand_chirality):
    """Render the hand's URDF in-memory from the xacro (hand_name: orcahand_v2 or orcahand_baby)."""
    xacro_path = os.path.join(
        get_package_share_directory("viz"),
        "models", hand_name, f"{hand_name}.urdf.xacro",
    )
    return ParameterValue(
        Command(['xacro ', xacro_path, ' hand_chirality:=', hand_chirality]),
        value_type=str,
    )


def spawn_hand_nodes(hand_chirality, enable_hand_controller=True, hand="v2"):
    """
    Spawn the ORCA hand controller and the retargeter for one side.
    arg: enable_hand_controller: skip the hand controller when it is already running
        (e.g. started by controllers_and_cameras.launch.py or orcahand_v2_controller_launch.yaml).
    arg: hand: v2 (full size) or baby; selects the controller config, URDF, scheme and retargeter configs.
    """
    hand_name = f"orcahand_{hand}"
    hand_scheme_filepath = os.path.join(get_package_share_directory("viz"), "models", hand_name, f"scheme_{hand_name}.yaml")
    mano_adjustments_filepath = os.path.join(get_package_share_directory("experiments"), "cfgs", "retargeter", f"mano_adjustment_{hand_name}.yaml")
    retargeter_cfg_filepath = os.path.join(get_package_share_directory("experiments"), "cfgs", "retargeter", f"retargeter_cfgs_{hand_name}.yaml")

    # HAND CONTROLLER NODE
    hand_controller_node = Node(
        package="hand_control",
        executable="hand_control_node.py",
        name="hand_controller_node",
        output="screen",
        namespace=hand_chirality,
        parameters=[
            {
                "hand_controller/hand_name": "orca_v2",
                "hand_controller/hand_chirality": hand_chirality,
                "hand_controller/hand_cfg_name": hand_name,
                "hand_controller/calibrate": False,
            }
        ],
    )

    retargeter_node = Node(
        package="retargeter",
        executable="retargeter_node.py",
        name="retargeter_node",
        output="screen",
        namespace=hand_chirality,
        parameters=[{
            "retarget/hand_scheme": hand_scheme_filepath,
            "retarget/hand_chirality": hand_chirality,
            "retarget/mano_adjustments": mano_adjustments_filepath,
            "retarget/retargeter_cfg": retargeter_cfg_filepath,
            "robot_description": _hand_robot_description(hand_name, hand_chirality),
        }],
    )
    return ([hand_controller_node] if enable_hand_controller else []) + [retargeter_node]



def launch_setup(context, *args, **kwargs):
    # the ORCA hands are right-handed only (src/hand_control/orca/configs/orcahand_*/right)
    LEFT_SIDE = False
    RIGHT_SIDE = True

    hand = LaunchConfiguration("hand").perform(context)
    if hand not in ("v2", "baby"):
        raise ValueError(f"hand:={hand}: use v2 or baby")
    teleop_arm = LaunchConfiguration("teleop_arm").perform(context).lower()
    # the Franka arm follows the glove's wrist only with the full-size hand on the arm, unless set explicitly
    TELEOP_ARM = (hand == "v2") if teleop_arm == "auto" else teleop_arm == "true"

    enable_hand_controller = LaunchConfiguration("enable_hand_controller").perform(context).lower() == "true"
    enable_keyboard_runner = LaunchConfiguration("enable_keyboard_runner").perform(context).lower() == "true"

    rokoko_ingress = Node(
                package="ingress",
                executable="rokoko_node.py",
                name="rokoko_node",
                output="log",
                parameters=[
                    {"rokoko_tracker/ip": "0.0.0.0"},
                    {"rokoko_tracker/port": 14043},
                    {"rokoko_tracker/use_coil": True}
                ],
            )

    arm_teleop_node = Node(
        package="experiments",
        executable="run_teleop_rokoko.py",
        name="arm_teleop_node",
        parameters=[
            {"enable_left": LEFT_SIDE},
            {"enable_right": RIGHT_SIDE},
        ],
        output="screen",
    )

    keyboard_ctrl = Node(
            package='experiments',
            executable='keyboard_runner.py',
            name='keyboard_runner_node',
            # Arguments are passed as a list of strings
            arguments=[
                '--teleop_pause_and_resume',
                '--teleop_back_to_init',
                '--retargeter',
            ] \
            + [arg for enabled, arg in zip([LEFT_SIDE, RIGHT_SIDE], ['--left_hand', '--right_hand']) if enabled],
            prefix='gnome-terminal  --' ,
            output='screen'
        )


    return (
        [rokoko_ingress]
        + ([keyboard_ctrl] if enable_keyboard_runner else [])
        + (spawn_hand_nodes("right", enable_hand_controller, hand) if RIGHT_SIDE else [])
        + (spawn_hand_nodes("left", enable_hand_controller, hand) if LEFT_SIDE else [])
        + ([arm_teleop_node] if TELEOP_ARM else [])
    )


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument(
            "hand", default_value="v2",
            description="Which ORCA hand: v2 (full size) or baby (scaled down; configs/orcahand_baby).",
        ),
        DeclareLaunchArgument(
            "teleop_arm", default_value="auto",
            description="true/false: start the Franka arm teleop; auto: only with hand:=v2.",
        ),
        DeclareLaunchArgument(
            "enable_hand_controller", default_value="true",
            description="false when the hand controller is already running elsewhere.",
        ),
        DeclareLaunchArgument(
            "enable_keyboard_runner", default_value="true",
            description="false to run without the keyboard_runner terminal.",
        ),
        OpaqueFunction(function=launch_setup),
    ])

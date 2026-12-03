"""EEG-driven driving, live: hold arrow keys for what you intend, a real subject's decoder decides.

  ros2 launch mujoco_car_sim bci.launch.py                          # sim, shared autonomy, subject 4
  ros2 launch mujoco_car_sim bci.launch.py mode:=direct subject:=2  # compare
  ros2 launch mujoco_car_sim bci.launch.py target:=rover            # real rover (sim window = preview)

Pipeline: intent_keyboard -> /bci/intended -> eeg_replay -> /eeg/intent -> bci_drive -> /cmd_vel
          -> sim car (target:=sim) or rover_bridge -> rover (target:=rover)
Hold Space to stop. On the rover there is no lidar yet, so only the intent filter part of shared
autonomy is active there.
"""
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def setup(context):
    get = lambda n: LaunchConfiguration(n).perform(context)
    target, mode = get('target'), get('mode')
    subject, period = int(get('subject')), float(get('period'))
    if target not in ('sim', 'rover'):
        raise RuntimeError("target must be 'sim' or 'rover'")
    on_rover = target == 'rover'
    bank_dir = get('bank_dir')
    nodes = [
        Node(package='mujoco_car_sim', executable='sim_node', output='screen',
             additional_env={'MUJOCO_GL': 'egl'},
             parameters=[{
                 'obstacles.count': 0 if on_rover else int(get('obstacles')),
                 'obstacles.seed': int(get('seed')),
                 'sensors.camera.enabled': False,
                 'sensors.lidar.enabled': not on_rover,
             }]),
        Node(package='mujoco_car_sim', executable='intent_keyboard', output='screen'),
        Node(package='mujoco_car_sim', executable='eeg_replay', output='screen',
             parameters=[{'subject': subject, 'period': period, 'bank_dir': bank_dir}]),
        Node(package='mujoco_car_sim', executable='bci_drive', output='screen',
             parameters=[{'mode': mode, 'subject': subject, 'bank_dir': bank_dir,
                          'use_scan': not on_rover,
                          'wheelbase': 0.33 if on_rover else 0.32,
                          'decision_timeout': 2.5 * period}]),
    ]
    if on_rover:
        nodes.append(Node(package='mujoco_car_sim', executable='rover_bridge', output='screen',
                          parameters=[{'rover_host': get('rover_host'), 'max_speed': 0.6}]))
    return nodes


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('target', default_value='sim', description='sim or rover'),
        DeclareLaunchArgument('mode', default_value='shared',
                              description='direct, shared, intent_only or safety_only'),
        DeclareLaunchArgument('subject', default_value='4', description='Graz 2a subject 1-9 to replay'),
        DeclareLaunchArgument('period', default_value='2.0', description='seconds between EEG decisions'),
        DeclareLaunchArgument('obstacles', default_value='40'),
        DeclareLaunchArgument('seed', default_value='3', description='obstacle layout (-1 = random)'),
        DeclareLaunchArgument('rover_host', default_value='192.168.0.149'),
        DeclareLaunchArgument('bank_dir', default_value='~/eeg-rover/eeg/results/replay'),
        OpaqueFunction(function=setup),
    ])

# Generate MetaWorld expert videos with scripted policies (the data used to train TimeRewarder).
#
# This documents exactly how the released expert demos were produced. The scripted
# policies still emit occasional failures; only episodes that reach the success
# threshold (--success-steps) are kept.

import argparse
import sys
sys.path.append("../RL")  # use this repo's vendored Meta-World (under RL/; includes the v3 envs)
sys.path.append("..")     # repo root, for repo_paths
import random
from pathlib import Path
from collections import deque

import cv2
import numpy as np
import pickle

import metaworld
import metaworld.policies as policies

from recorder import VideoRecorder
from models.repo_paths import mw_task_to_id

# The 10 released tasks. To add a task, add it here plus to POLICY / CAMERA / NUM_STEPS below.
TEXT_DESCRIPTION = {
    'drawer-open-v2': 'Opening drawer',
    'door-open-v2': 'Opening door',
    'window-open-v2': 'Opening window',
    'window-close-v2': 'Closing window',
    'button-press-topdown-v2': 'Pressing button from top',
    'lever-pull-v2': 'Pulling lever',
    'plate-slide-v2': 'Sliding plate into gate',
    'stick-push-v2': 'Pushing kettle with stick',
    'basketball-v3': 'Moving ball to above basket',
    'disassemble-v2': 'Disassembling ring from rod',
}

DEFAULT_ENV_NAMES = list(TEXT_DESCRIPTION.keys())

# Scripted policy per task.
POLICY = {
    'drawer-open-v2': policies.SawyerDrawerOpenV2Policy,
    'door-open-v2': policies.SawyerDoorOpenV2Policy,
    'window-open-v2': policies.SawyerWindowOpenV2Policy,
    'window-close-v2': policies.SawyerWindowCloseV2Policy,
    'button-press-topdown-v2': policies.SawyerButtonPressTopdownV2Policy,
    'lever-pull-v2': policies.SawyerLeverPullV2Policy,
    'plate-slide-v2': policies.SawyerPlateSlideV2Policy,
    'stick-push-v2': policies.SawyerStickPushV2Policy,
    'basketball-v3': policies.SawyerBasketballV2Policy,
    'disassemble-v2': policies.SawyerDisassembleV2Policy,
}

# Render camera per task (chosen so the manipulated object stays in view).
CAMERA = {
    'drawer-open-v2': 'corner',
    'door-open-v2': 'corner3',
    'window-open-v2': 'corner3',
    'window-close-v2': 'corner3',
    'button-press-topdown-v2': 'corner',
    'lever-pull-v2': 'corner4',
    'plate-slide-v2': 'corner',
    'stick-push-v2': 'corner',
    'basketball-v3': 'corner',
    'disassemble-v2': 'corner',
}

# Scripted-policy horizon per task (env steps before the random start offset is added).
NUM_STEPS = {
    'drawer-open-v2': 125,
    'door-open-v2': 125,
    'window-open-v2': 125,
    'window-close-v2': 125,
    'button-press-topdown-v2': 125,
    'lever-pull-v2': 125,
    'plate-slide-v2': 125,
    'stick-push-v2': 125,
    'basketball-v3': 175,
    'disassemble-v2': 125,
}


def _stacked(pixel, size, stack):
    """Resize a render to size x size, CHW, and append to a length-3 frame stack."""
    frame = np.transpose(cv2.resize(pixel.copy(), (size, size)), (2, 0, 1))
    stack.append(frame)
    while len(stack) < 3:
        stack.append(frame)
    return np.concatenate(stack, axis=0)


def generate_task_demos(env_name, args):
    save_dir = Path(args.output_dir) / env_name
    save_dir.mkdir(parents=True, exist_ok=True)

    print(f"Generating demos for: {env_name}")
    policy = POLICY[env_name]()
    mt1 = metaworld.MT1(env_name)
    env = mt1.train_classes[env_name]()
    num_goals = len(mt1.train_tasks)
    video_recorder = VideoRecorder(save_dir, camera_name=CAMERA[env_name],
                                   render_size=args.render_size, fps=args.fps)

    images_list, large_images_list = [], []
    observations_list, actions_list, rewards_list = [], [], []
    label_train, label_val = [], []

    count = 0
    episode = 0
    fail_episode = 0
    while episode < args.num_demos and fail_episode < args.max_fail:
        video_recorder.init(env)
        images, large_images = [], []
        observations, actions, rewards = [], [], []
        image_stack = deque([], maxlen=3)
        large_image_stack = deque([], maxlen=3)
        goal_achieved = 0

        # Cycle deterministically through the benchmark's goals.
        task = mt1.train_tasks[count % num_goals]
        count += 1
        env.set_task(task)
        observation = env.reset()

        # Randomized start: replay a noisy first action for `move_step` steps so demos
        # begin from varied states rather than always the canonical reset pose.
        move_step = random.randint(0, args.max_move_step)
        num_steps = NUM_STEPS[env_name] + move_step
        move_action = None

        for step in range(num_steps):
            action = policy.get_action(observation)
            if step == 0:
                first_action = np.clip(action, -1.0, 1.0)
                noise = np.random.normal(0, args.noise_level, size=action.shape)
                move_action = np.clip(first_action + noise, -1.0, 1.0)
            if step <= move_step:
                action = move_action
            action = np.clip(action, -1.0, 1.0)

            observation[-3:] = 0  # zero out the goal coordinates (reward must come from pixels)
            if step > move_step:
                pixel = env.render(offscreen=True, camera_name=CAMERA[env_name])
                images.append(_stacked(pixel, args.small_size, image_stack))
                large_images.append(_stacked(pixel, args.large_size, large_image_stack))
                actions.append(action)
                observations.append(observation)
            observation, reward, done, info = env.step(action)
            if step > move_step:
                rewards.append(reward)
                video_recorder.record(env)
                goal_achieved += info['success']
            if goal_achieved >= args.success_steps:
                break

        # Keep only successful trajectories.
        if not goal_achieved:
            fail_episode += 1
            continue

        episode += 1
        if episode <= args.num_train_demos:
            images_list.append(np.array(images))
            large_images_list.append(np.array(large_images))
            observations_list.append(np.array(observations))
            actions_list.append(np.array(actions))
            rewards_list.append(np.array(rewards))

        video_name = f'{env_name}_{episode}.mp4'
        video_recorder.save(video_name)
        (label_train if episode <= args.num_train_demos else label_val).append(f'{video_name} 0')

    # Write metadata once (overwrites on re-run).
    (save_dir / 'text.csv').write_text(f'id,name\n0,{TEXT_DESCRIPTION[env_name]}\n')
    (save_dir / 'label.txt').write_text('\n'.join(label_train))
    (save_dir / 'label_val.txt').write_text('\n'.join(label_val))

    if args.save_pkl:
        payload = [images_list, observations_list, actions_list, rewards_list, large_images_list]
        with open(save_dir / 'expert_demos.pkl', 'wb') as f:
            pickle.dump(payload, f)

    print(f"  kept {episode} demos ({fail_episode} failures skipped)")


def main():
    p = argparse.ArgumentParser(description='Generate MetaWorld expert videos for TimeRewarder training.')
    p.add_argument('--task', action='append', dest='tasks',
                   help='Task id (e.g. drawer-open-v2). Repeatable. Default: the 10 released tasks.')
    p.add_argument('--output-dir', default='demos',
                   help='Root output directory (a per-task subfolder is created under it).')
    p.add_argument('--save-pkl', action='store_true',
                   help='Also write expert_demos.pkl (large; needed only for the OT / GAIfO / BC baselines).')
    # Collection size
    p.add_argument('--num-demos', type=int, default=200, help='Successful demos to collect per task.')
    p.add_argument('--num-train-demos', type=int, default=100,
                   help='First N demos go to label.txt (train); the rest to label_val.txt.')
    p.add_argument('--max-fail', type=int, default=2000, help='Give up on a task after this many failed episodes.')
    # Trajectory shaping
    p.add_argument('--max-move-step', type=int, default=50,
                   help='Max length of the random noisy-action start (sampled uniformly in [0, this]).')
    p.add_argument('--noise-level', type=float, default=2.0, help='Std of the Gaussian noise on the start action.')
    p.add_argument('--success-steps', type=int, default=10,
                   help='Stop an episode once this many success frames are seen.')
    # Rendering
    p.add_argument('--small-size', type=int, default=84, help='Side length of the small stacked frames.')
    p.add_argument('--large-size', type=int, default=224, help='Side length of the large stacked frames.')
    p.add_argument('--render-size', type=int, default=256, help='Side length of the saved video frames.')
    p.add_argument('--fps', type=int, default=20, help='FPS of the saved mp4s.')
    args = p.parse_args()

    for env_name in (args.tasks if args.tasks else DEFAULT_ENV_NAMES):
        generate_task_demos(mw_task_to_id(env_name), args)


if __name__ == '__main__':
    main()

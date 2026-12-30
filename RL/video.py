import cv2
try:
    import imageio.v2 as imageio  # imageio>=2.26 / v3 API shim
except ImportError:
    import imageio  # older imageio has no imageio.v2
import numpy as np


class VideoRecorder:
    def __init__(self, root_dir, render_size=256, fps=20):
        if root_dir is not None:
            self.save_dir = root_dir / 'eval_video'
            self.save_dir.mkdir(exist_ok=True)
        else:
            self.save_dir = None

        self.render_size = render_size
        self.fps = fps
        self.frames = []

    def init(self, enabled=True):
        self.frames = []
        self.enabled = self.save_dir is not None and enabled

    def record(self, obs):
        if not self.enabled:
            return

        frame = obs["pixels_large"][-3:]

        # (C,H,W) -> (H,W,C)
        if frame.ndim == 3 and frame.shape[0] in [3, 4]:
            frame = frame.transpose(1, 2, 0)

        frame = cv2.resize(frame, (self.render_size, self.render_size))
        self.frames.append(np.ascontiguousarray(frame))

    def save(self, file_name):
        if not self.enabled:
            return

        path = self.save_dir / file_name

        writer = imageio.get_writer(
            str(path),
            fps=self.fps,
            format="FFMPEG",
            codec="libx264",
            quality=8
        )

        for frame in self.frames:
            writer.append_data(frame)

        writer.close()


class TrainVideoRecorder:
    def __init__(self, root_dir, render_size=256, fps=20):
        if root_dir is not None:
            self.save_dir = root_dir / 'train_video'
            self.save_dir.mkdir(exist_ok=True)
        else:
            self.save_dir = None

        self.render_size = render_size
        self.fps = fps
        self.frames = []

    def init(self, obs, enabled=True):
        self.frames = []
        self.enabled = self.save_dir is not None and enabled
        self.record(obs)

    def record(self, obs):
        if self.enabled:
            frame = cv2.resize(obs[-3:].transpose(1, 2, 0),
                               dsize=(self.render_size, self.render_size),
                               interpolation=cv2.INTER_CUBIC)
            self.frames.append(np.ascontiguousarray(frame))

    def save(self, file_name):
        if not self.enabled:
            return

        path = self.save_dir / file_name

        writer = imageio.get_writer(
            str(path),
            fps=self.fps,
            format="FFMPEG",
            codec="libx264",
            quality=8
        )

        for frame in self.frames:
            writer.append_data(frame)

        writer.close()

    def save_episode(self, stem, proxy_reward, env_reward):
        """Save ``{stem}.mp4`` and aligned reward arrays for the same episode."""
        self.save(f'{stem}.mp4')
        if self.save_dir is None:
            return
        np.savez(
            self.save_dir / f'{stem}_rewards.npz',
            proxy_reward=np.asarray(proxy_reward, dtype=np.float32),
            env_reward=np.asarray(env_reward, dtype=np.float32),
        )

from utils.frame_sampler import sample_frames
from ai.feature_utils import build_feature_vector
from crypto.he_encryptor import encrypt_vector
from detection.detector import detect_copy


def check_and_register(video_path):

    frames=sample_frames(video_path)

    features=build_feature_vector(frames)

    encrypted=encrypt_vector(features)

    similarity=detect_copy(encrypted)

    copied = similarity > 0.85

    return copied, similarity
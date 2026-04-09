import cv2

def get_video_info(path):

    cap=cv2.VideoCapture(path)

    fps=cap.get(cv2.CAP_PROP_FPS)
    frames=cap.get(cv2.CAP_PROP_FRAME_COUNT)

    duration=frames/fps if fps else 0

    cap.release()

    return {
        "fps":fps,
        "frames":frames,
        "duration":duration
    }
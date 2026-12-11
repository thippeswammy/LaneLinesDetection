"""Quick environment diagnostic for CUDA availability across PyTorch, ONNX Runtime, and TensorFlow."""


def check_pytorch() -> None:
    try:
        import torch

        available = torch.cuda.is_available()
        print(f"[PyTorch] CUDA available: {available}")
        if available:
            print(f"  GPU count: {torch.cuda.device_count()}")
            print(f"  GPU name:  {torch.cuda.get_device_name(0)}")
            print(f"  CUDA ver:  {torch.version.cuda}")
    except ImportError:
        print("[PyTorch] Not installed")


def check_onnxruntime() -> None:
    try:
        import onnxruntime as ort

        print(f"[ONNX Runtime] Available providers: {ort.get_available_providers()}")
    except ImportError:
        print("[ONNX Runtime] Not installed")


def check_tensorflow() -> None:
    try:
        import tensorflow as tf

        gpus = tf.config.list_physical_devices("GPU")
        print(f"[TensorFlow] GPU devices: {len(gpus)}")
        build_info = tf.sysconfig.get_build_info()
        if "cudnn_version" in build_info:
            print(f"  cuDNN version: {build_info['cudnn_version']}")
    except ImportError:
        print("[TensorFlow] Not installed")


if __name__ == "__main__":
    check_pytorch()
    check_onnxruntime()
    check_tensorflow()

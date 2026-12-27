"""Runs on the Windows PC, sent there by pipeline/pc_whisper.py. Not imported here.

pc_transcribe.py get MODEL FOLDER                  download a model
pc_transcribe.py run MODEL FOLDER LANGUAGE DEVICE  transcribe audio.wav and print the result
"""

import base64
import json
import os
import sys
import sysconfig
import zlib


def find_libraries():
    """Windows looks for the CUDA and Visual C++ libraries pip installed only where it's told to."""
    packages = sysconfig.get_path("purelib")
    folders = [os.path.join(packages, "nvidia", "cublas", "bin"), sysconfig.get_path("scripts")]
    for folder in filter(os.path.isdir, folders):
        os.add_dll_directory(folder)
        os.environ["PATH"] = folder + os.pathsep + os.environ["PATH"]


def main():
    action, name, folder = sys.argv[1:4]
    if os.name == "nt":
        find_libraries()
    import ctranslate2
    from faster_whisper import BatchedInferencePipeline, WhisperModel, download_model

    folder = os.path.join(folder, name)
    if action == "get":
        done = os.path.join(folder, "complete")
        if not os.path.exists(done):
            print("Downloading the Whisper model", name, flush=True)
            download_model(name, output_dir=folder)
            open(done, "w").close()
        return

    language, device = sys.argv[4:6]
    if device == "cuda" and not ctranslate2.get_cuda_device_count():
        sys.exit("NO GPU")
    kinds = ctranslate2.get_supported_compute_types(device)
    model = WhisperModel(folder, device=device, compute_type="float16" if "float16" in kinds else "int8")
    segments, _ = BatchedInferencePipeline(model).transcribe(
        "audio.wav", word_timestamps=True, vad_filter=True,
        vad_parameters={"min_silence_duration_ms": 500}, beam_size=1, batch_size=8,
        language=None if language == "auto" else language)
    result = [{"start": float(s.start), "end": float(s.end), "text": s.text,
               "words": [[w.word, float(w.start), float(w.end)] for w in s.words or []]}
              for s in segments]
    packed = base64.b64encode(zlib.compress(json.dumps(result).encode())).decode()
    print(f"<transcript>{packed}</transcript>", flush=True)


main()

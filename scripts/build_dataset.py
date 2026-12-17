import os
import subprocess
import whisper

input_audio = r"C:\Users\marye\piper-training\raw\clean_speaker.wav"
wav_out_dir = r"C:\Users\marye\piper-training\wavs"
csv_out_path = r"C:\Users\marye\piper-training\metadata.csv"

os.makedirs(wav_out_dir, exist_ok=True)

print("Transcribing and slicing audio...")
model = whisper.load_model("medium")
result = model.transcribe(input_audio)

with open(csv_out_path, "w", encoding="utf-8") as csv_file:
    idx = 1
    for seg in result["segments"]:
        start = seg["start"]
        end = seg["end"]
        duration = end - start
        text = seg["text"].strip()

        if 1.5 <= duration <= 12.0 and len(text) > 2:
            filename = f"utt_{idx:04d}.wav"
            out_path = os.path.join(wav_out_dir, filename)

            cmd = [
                "ffmpeg", "-y", "-i", input_audio,
                "-ss", str(start), "-to", str(end),
                "-ar", "22050", "-ac", "1", "-c:a", "pcm_s16le",
                out_path
            ]
            subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

            csv_file.write(f"{filename}|{text}\n")
            idx += 1

print(f"Done! Created {idx - 1} clips and saved metadata.csv.")

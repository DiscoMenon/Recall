import whisper
import os

def transcribe_audio(filepath, model_size="base"):
    print(f"Loading Whisper model ({model_size})...")
    model = whisper.load_model(model_size)
    
    print(f"Transcribing {filepath}...")
    print("This may take a minute depending on file length...\n")
    
    result = model.transcribe(filepath)
    
    transcript = result["text"].strip()
    
    segments = result["segments"]
    
    formatted = format_transcript(segments)
    
    return transcript, formatted

def format_transcript(segments):
    lines = []
    for seg in segments:
        start = format_time(seg["start"])
        end = format_time(seg["end"])
        text = seg["text"].strip()
        lines.append(f"[{start} - {end}] {text}")
    return "\n".join(lines)

def format_time(seconds):
    mins = int(seconds // 60)
    secs = int(seconds % 60)
    return f"{mins:02d}:{secs:02d}"

def transcribe_and_save(filepath, output_path="data/transcript.txt"):
    raw, formatted = transcribe_audio(filepath)
    
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(formatted)
    
    print(f"Transcript saved to {output_path}\n")
    print("Preview (first 500 chars):")
    print(raw[:500])
    
    return raw, formatted

if __name__ == "__main__":
    import sys
    if len(sys.argv) < 2:
        print("Usage: python transcriber.py <path_to_audio_or_video>")
    else:
        transcribe_and_save(sys.argv[1])